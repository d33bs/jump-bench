"""MorphEm embeddings of nucleus-centered crops: a separate pass that needs a GPU.

MorphEm is a ViT-Small trained with DINO on CHAMMI-75. It embeds one channel at a
time (384 numbers), so a five-channel crop gives 5 x 384 numbers.

Conditions (same names as the CellProfiler-style features):

- ``A_dense``: crops of the original images at the baseline segmentation's nuclei.
- ``B_<apr>``: crops of the APR-reconstructed images at the same nuclei.
- ``C_<apr>``: crops of the APR-reconstructed images at the nuclei found there.

Torch is imported inside the functions that use it, so the crop geometry and the
analysis run without it.
"""

from __future__ import annotations

import json
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import ndimage

from jump_bench import apr as aprmod
from jump_bench import data, segmentation, workflow
from jump_bench.config import Config, DataPaths, channel_names

EMBEDDING_DIM = 384
MODEL_SIZE = 224
SATURATED_VALUE = 255
NOISE_LOW = 200.0
NORM_EPS = 1e-7
FEATURE_PREFIX = "MorphEm_Feature"
BASELINE = "A_dense"
MAX_8BIT_BODY = 254
ID_COLUMNS = ["image_id", "well", "site", "condition"]
META_COLUMNS = [
    "object_id",
    "center_row",
    "center_col",
    "nucleus_area",
    "cell_area",
    "cell_contained",
    "pad_fraction",
    "saturated_fraction",
]


def morphem_dir(paths: DataPaths) -> Path:
    """Folder for everything the MorphEm pass writes."""
    return paths.warehouse / "morphem"


def cells_path(paths: DataPaths, condition: str, image_id: str) -> Path:
    """Parquet file with the embeddings of one field in one condition."""
    well = image_id.split("__")[1]
    return morphem_dir(paths) / "cells" / condition / well / f"{image_id}.parquet"


def feature_names(channels: list[str]) -> list[str]:
    """Channel-last names ``MorphEm_Feature<d>_<channel>``, channel by channel."""
    return [f"{FEATURE_PREFIX}{d}_{c}" for c in channels for d in range(EMBEDDING_DIM)]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """The embedding columns of a table, in file order."""
    return [c for c in frame.columns if c.startswith(FEATURE_PREFIX)]


def conditions_for(config: Config, in_apr_subset: bool) -> list[str]:
    """Conditions a field gets: the baseline, plus B and C for the APR subset."""
    names = [BASELINE]
    if in_apr_subset:
        for setting in aprmod.configs_from(config):
            names += [f"B_{setting.id}", f"C_{setting.id}"]
    return names


# --------------------------------------------------------------------- crops


@dataclass(frozen=True)
class CropSet:
    """Crops of one field: object table and ``(n, channels, size, size)`` uint8."""

    meta: pd.DataFrame
    pixels: np.ndarray


def cut(
    image: np.ndarray, row: int, col: int, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Square window centered on (row, col); outside the image is zero and not valid."""
    top, left = row - size // 2, col - size // 2
    out = np.zeros((size, size), dtype=image.dtype)
    valid = np.zeros((size, size), dtype=bool)
    r0, r1 = max(top, 0), min(top + size, image.shape[0])
    c0, c1 = max(left, 0), min(left + size, image.shape[1])
    if r1 > r0 and c1 > c0:
        out[r0 - top : r1 - top, c0 - left : c1 - left] = image[r0:r1, c0:c1]
        valid[r0 - top : r1 - top, c0 - left : c1 - left] = True
    return out, valid


def to_uint8(crop: np.ndarray, valid: np.ndarray, saturated: np.ndarray) -> np.ndarray:
    """Rescale one channel of one crop to 8 bits.

    Saturated camera pixels become 255 and every other valid pixel is scaled to 0-254
    from the crop's own range. Padding stays 0. The model replaces 255 by noise, so
    only saturated pixels may reach it.
    """
    out = np.zeros(crop.shape, dtype=np.uint8)
    body = valid & ~saturated
    if body.any():
        low, high = float(crop[body].min()), float(crop[body].max())
        if high > low:
            scaled = (crop[body] - low) / (high - low) * MAX_8BIT_BODY
            out[body] = np.rint(scaled).astype(np.uint8)
    out[saturated & valid] = SATURATED_VALUE
    return out


def build_crops(
    images: dict[str, np.ndarray],
    saturated: dict[str, np.ndarray],
    nuclei: np.ndarray,
    cells: np.ndarray,
    channels: list[str],
    size: int,
) -> CropSet:
    """Cut a crop around every nucleus, one plane per channel.

    ``cell_contained`` is True when the bounding box of the nucleus's cell (the cell
    with the same label) lies fully inside the crop.
    """
    ids = np.unique(nuclei)
    ids = ids[ids > 0]
    columns = ["object_id", *META_COLUMNS[1:]]
    if len(ids) == 0:
        empty = np.zeros((0, len(channels), size, size), dtype=np.uint8)
        return CropSet(pd.DataFrame({c: [] for c in columns}), empty)
    centers = np.asarray(
        ndimage.center_of_mass(np.ones_like(nuclei), nuclei, ids), dtype=np.float64
    )
    nucleus_area = np.bincount(nuclei.ravel(), minlength=int(ids.max()) + 1)
    cell_area = np.bincount(cells.ravel(), minlength=int(ids.max()) + 1)
    boxes = ndimage.find_objects(cells)
    pixels = np.zeros((len(ids), len(channels), size, size), dtype=np.uint8)
    rows = []
    for i, (object_id, center) in enumerate(zip(ids, centers, strict=True)):
        row, col = round(center[0]), round(center[1])
        top, left = row - size // 2, col - size // 2
        valid_any = None
        saturated_count = 0
        for j, name in enumerate(channels):
            crop, valid = cut(images[name], row, col, size)
            hot, _ = cut(saturated[name], row, col, size)
            pixels[i, j] = to_uint8(crop, valid, hot & valid)
            saturated_count += int((hot & valid).sum())
            valid_any = valid
        valid_total = int(valid_any.sum()) if valid_any is not None else 0
        box = boxes[object_id - 1] if object_id - 1 < len(boxes) else None
        contained = bool(
            box is not None
            and box[0].start >= top
            and box[0].stop <= top + size
            and box[1].start >= left
            and box[1].stop <= left + size
        )
        rows.append(
            {
                "object_id": int(object_id),
                "center_row": float(center[0]),
                "center_col": float(center[1]),
                "nucleus_area": int(nucleus_area[object_id]),
                "cell_area": int(cell_area[object_id]),
                "cell_contained": contained,
                "pad_fraction": 1.0 - valid_total / (size * size),
                "saturated_fraction": saturated_count
                / max(valid_total * len(channels), 1),
            }
        )
    return CropSet(pd.DataFrame(rows), pixels)


# ------------------------------------------------------------------ the model


def card_transform(batch: Any, generator: Any) -> Any:  # noqa: ANN401
    """The model card's transforms for single-channel crops, applied per crop.

    Saturated (255) pixels get uniform noise in [200, 255), each crop is normalized
    with its own mean and variance, then resized to 224 x 224 with antialiasing.
    ``batch`` is ``(n, 1, size, size)`` float32 on the model's device.
    """
    import torch  # ty: ignore[import-not-found]
    from torch.nn import functional  # ty: ignore[import-not-found]

    noise = torch.empty_like(batch).uniform_(
        NOISE_LOW, float(SATURATED_VALUE), generator=generator
    )
    batch = torch.where(batch == SATURATED_VALUE, noise, batch)
    mean = batch.mean(dim=(2, 3), keepdim=True)
    variance = batch.var(dim=(2, 3), unbiased=False, keepdim=True)
    batch = (batch - mean) / torch.sqrt(variance + NORM_EPS)
    if batch.shape[-1] != MODEL_SIZE:
        batch = functional.interpolate(
            batch,
            size=(MODEL_SIZE, MODEL_SIZE),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
    return batch


def noise_seed(key: str, seed: int) -> int:
    """Stable 32-bit seed for the saturation noise of one field and condition."""
    return (zlib.crc32(key.encode()) ^ int(seed)) & 0xFFFFFFFF


class Embedder:
    """Runs a MorphEm model over crops, one channel at a time."""

    def __init__(self, model: Any, device: str, batch_size: int, seed: int) -> None:  # noqa: ANN401
        self.model = model.to(device).eval()
        self.device = device
        self.batch_size = int(batch_size)
        self.seed = int(seed)

    @classmethod
    def load(
        cls, model_dir: Path, batch_size: int, seed: int, device: str = "cuda"
    ) -> Embedder:
        """Load the pinned model from a local folder.

        Fails when ``device`` is ``cuda`` and no GPU is usable: a silent fall back to
        the CPU would be about 100 times slower.
        """
        import torch  # ty: ignore[import-not-found]
        from transformers import AutoModel  # ty: ignore[import-not-found]

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("no CUDA device; pass device='cpu' to allow the CPU")
        model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True)
        return cls(model, device, batch_size, seed)

    def embed(self, pixels: np.ndarray, key: str) -> np.ndarray:
        """Embeddings ``(n, channels * 384)``, channel after channel."""
        import torch  # ty: ignore[import-not-found]

        n, n_channels = pixels.shape[0], pixels.shape[1]
        out = np.zeros((n, n_channels * EMBEDDING_DIM), dtype=np.float32)
        if n == 0:
            return out
        generator = torch.Generator(device=self.device)
        generator.manual_seed(noise_seed(key, self.seed))
        with torch.inference_mode():
            for c in range(n_channels):
                for start in range(0, n, self.batch_size):
                    chunk = pixels[start : start + self.batch_size, c]
                    batch = torch.from_numpy(np.ascontiguousarray(chunk))
                    batch = batch.to(self.device).float().unsqueeze(1)
                    batch = card_transform(batch, generator)
                    cls_token = self.model.forward_features(batch)["x_norm_clstoken"]
                    out[
                        start : start + len(chunk),
                        c * EMBEDDING_DIM : (c + 1) * EMBEDDING_DIM,
                    ] = cls_token.float().cpu().numpy()
        return out

    def describe(self) -> dict[str, Any]:
        """Versions and device for the run record."""
        import torch  # ty: ignore[import-not-found]
        import torchvision  # ty: ignore[import-not-found]
        import transformers  # ty: ignore[import-not-found]

        info: dict[str, Any] = {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "device": self.device,
            "batch_size": self.batch_size,
            "seed": self.seed,
        }
        if self.device == "cuda":
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = str(torch.version.cuda)
        return info


def model_directory(paths: DataPaths) -> Path:
    """Where the pinned model files live (outside Git, with the other large data)."""
    return paths.models / "morphem"


def download_model(config: Config, paths: DataPaths) -> Path:
    """Download the pinned model revision once (never fetched while a pass runs)."""
    from huggingface_hub import snapshot_download  # ty: ignore[import-not-found]

    settings = config["morphem"]
    target = model_directory(paths)
    snapshot_download(
        repo_id=settings["model_id"],
        revision=settings["revision"],
        local_dir=str(target),
        allow_patterns=["*.json", "*.py", "*.safetensors", "*.md"],
    )
    return target


# ----------------------------------------------------------- the pass itself


@dataclass(frozen=True)
class Prepared:
    """Crops of one field and condition, ready for the GPU."""

    condition: str
    crops: CropSet
    seconds: float


def _mask_file(paths: DataPaths, segmentation_id: str, image_id: str) -> Path:
    well = image_id.split("__")[1]
    return paths.warehouse / "masks" / segmentation_id / well / f"{image_id}.npz"


def _restored(
    paths: DataPaths, setting: aprmod.AprConfig, image_id: str, channels: list[str]
) -> dict[str, np.ndarray]:
    well = image_id.split("__")[1]
    out = {}
    for name in channels:
        file = (
            paths.warehouse / "apr" / setting.id / well / f"{image_id}__{name}.cpa-apr"
        )
        out[name], _ = aprmod.decode(file.read_bytes())
    return out


def prepare_field(
    config: Config,
    paths: DataPaths,
    row: dict[str, Any],
    wanted: list[str],
    illumination: dict[str, np.ndarray],
) -> list[Prepared]:
    """Read and correct one field, then cut the crops of every wanted condition."""
    settings = config["morphem"]
    size = int(settings["crop_size"])
    limit = int(settings["saturation_value"])
    channels = channel_names(config)
    image_id = row["image_id"]
    labels_a = segmentation.load_masks(_mask_file(paths, "seg_dense", image_id))
    prepared: list[Prepared] = []

    def crops_for(
        planes: dict[str, np.ndarray], tolerance: int, labels: dict[str, np.ndarray]
    ) -> CropSet:
        corrected = {
            n: data.illumination_correct(planes[n], illumination[n]) for n in channels
        }
        hot = {n: planes[n] >= limit - tolerance for n in channels}
        return build_crops(
            corrected, hot, labels["Nuclei"], labels["Cells"], channels, size
        )

    if BASELINE in wanted:
        start = time.perf_counter()
        raw = data.read_field(row, channels).images
        prepared.append(
            Prepared(BASELINE, crops_for(raw, 0, labels_a), time.perf_counter() - start)
        )
    for setting in aprmod.configs_from(config):
        names = {f"B_{setting.id}", f"C_{setting.id}"} & set(wanted)
        if not names:
            continue
        start = time.perf_counter()
        restored = _restored(paths, setting, image_id, channels)
        if f"B_{setting.id}" in names:
            crops = crops_for(restored, setting.tolerance, labels_a)
            prepared.append(
                Prepared(f"B_{setting.id}", crops, time.perf_counter() - start)
            )
        if f"C_{setting.id}" in names:
            start = time.perf_counter()
            labels_c = segmentation.load_masks(
                _mask_file(paths, f"seg_{setting.id}", image_id)
            )
            crops = crops_for(restored, setting.tolerance, labels_c)
            prepared.append(
                Prepared(f"C_{setting.id}", crops, time.perf_counter() - start)
            )
    return prepared


def write_cells(
    path: Path,
    row: dict[str, Any],
    condition: str,
    crops: CropSet,
    features: np.ndarray,
    channels: list[str],
) -> int:
    """Write one field's embeddings to a Parquet file (temporary file, then rename)."""
    meta = crops.meta
    n = len(meta)
    columns: dict[str, Any] = {
        "image_id": [row["image_id"]] * n,
        "well": [row["image_id"].split("__")[1]] * n,
        "site": np.full(n, int(row["site"]), dtype=np.int32),
        "condition": [condition] * n,
    }
    for name in META_COLUMNS:
        columns[name] = meta[name].to_numpy()
    for i, name in enumerate(feature_names(channels)):
        columns[name] = features[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(pa.table(columns), temporary, compression="zstd")
    temporary.replace(path)
    return path.stat().st_size


def pending_work(
    config: Config,
    paths: DataPaths,
    table: pd.DataFrame,
    apr_fields: frozenset[str],
    wells: list[str] | None = None,
    limit: int | None = None,
    include: tuple[str, ...] = ("A", "B", "C"),
) -> list[tuple[dict[str, Any], list[str]]]:
    """Fields with at least one missing output, and the conditions still missing."""
    rows = table.sort_values("image_id").to_dict("records")
    if wells:
        rows = [r for r in rows if r["well"] in set(wells)]
    work = []
    for row in rows:
        image_id = row["image_id"]
        wanted = [
            c
            for c in conditions_for(config, image_id in apr_fields)
            if c[0] in include and not cells_path(paths, c, image_id).exists()
        ]
        if wanted:
            work.append((row, wanted))
    return work[:limit] if limit else work


def run_pass(
    config: Config,
    paths: DataPaths,
    embedder: Embedder,
    work: list[tuple[dict[str, Any], list[str]]],
    prefetch: int = 3,
    log: Any = print,  # noqa: ANN401
) -> dict[str, Any]:
    """Embed every field in ``work``. Crops are prepared by threads, the GPU stays busy.

    Fields that fail are recorded under ``morphem/failures`` and skipped.
    """
    folder = morphem_dir(paths)
    for sub in ("timing", "failures"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    channels = channel_names(config)
    illumination = data.load_illumination(config, paths)
    started = time.perf_counter()
    done = failed = crops_total = 0
    queue: deque[Any] = deque()
    items = iter(work)

    with ThreadPoolExecutor(max_workers=max(prefetch, 1)) as pool:

        def submit() -> None:
            item = next(items, None)
            if item is not None:
                row, wanted = item
                future = pool.submit(
                    prepare_field, config, paths, row, wanted, illumination
                )
                queue.append((row, future))

        for _ in range(prefetch * 2):
            submit()
        while queue:
            row, future = queue.popleft()
            submit()
            image_id = row["image_id"]
            try:
                prepared = future.result()
                timing: dict[str, Any] = {"image_id": image_id, "conditions": {}}
                for item in prepared:
                    begin = time.perf_counter()
                    features = embedder.embed(
                        item.crops.pixels, f"{image_id}|{item.condition}"
                    )
                    embed_seconds = time.perf_counter() - begin
                    begin = time.perf_counter()
                    size = write_cells(
                        cells_path(paths, item.condition, image_id),
                        row,
                        item.condition,
                        item.crops,
                        features,
                        channels,
                    )
                    n = len(item.crops.meta)
                    crops_total += n
                    timing["conditions"][item.condition] = {
                        "crops": n,
                        "prepare_seconds": item.seconds,
                        "embed_seconds": embed_seconds,
                        "write_seconds": time.perf_counter() - begin,
                        "bytes": size,
                    }
                (folder / "timing" / f"{image_id}.json").write_text(
                    json.dumps(timing), encoding="utf-8"
                )
                done += 1
            except Exception as error:
                failed += 1
                (folder / "failures" / f"{image_id}.json").write_text(
                    json.dumps({"image_id": image_id, "error": repr(error)}),
                    encoding="utf-8",
                )
            elapsed = time.perf_counter() - started
            handled = done + failed
            eta = elapsed / handled * (len(work) - handled)
            log(
                f"{time.strftime('%H:%M:%S')} {handled}/{len(work)} {image_id} "
                f"failed={failed} crops={crops_total} elapsed={elapsed:.0f}s "
                f"eta={eta:.0f}s"
            )
    return {
        "fields": done,
        "failed": failed,
        "crops": crops_total,
        "seconds": time.perf_counter() - started,
    }


def experiment_record(
    config: Config, embedder: Embedder, model_dir: Path, repo: Path
) -> dict[str, Any]:
    """Everything needed to repeat the pass, written next to the embeddings."""
    weights = next(model_dir.glob("*.safetensors"), None)
    digest = ""
    if weights is not None:
        import hashlib

        sha = hashlib.sha256()
        with weights.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                sha.update(block)
        digest = sha.hexdigest()
    return {
        "settings": config["morphem"],
        "model_sha256": digest,
        "runtime": embedder.describe(),
        "git": workflow.git_revision(repo),
        "hardware": workflow.hardware_description(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
