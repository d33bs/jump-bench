"""Per-field processing, benchmark instrumentation, and the restartable plate runner."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cp_anywhere as cp
import numpy as np
import pandas as pd
import psutil
from PIL import Image

from jump_bench import apr as aprmod
from jump_bench import data, features, quality, segmentation
from jump_bench.config import Config, DataPaths

if TYPE_CHECKING:
    from collections.abc import Generator

    from cp_anywhere import autosegment

JPEG_QUALITY = 85
PREVIEW_PERCENTILES = (0.5, 99.8)
DENSE = "dense"
KB = 1024


def sha256_file(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class FieldRecord:
    """Everything one field produces for the warehouse tables."""

    image_id: str
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def add(self, table: str, row: dict[str, Any]) -> None:
        """Append one row to a named table."""
        self.tables.setdefault(table, []).append(row)

    def extend(self, table: str, rows: list[dict[str, Any]]) -> None:
        """Append many rows to a named table."""
        self.tables.setdefault(table, []).extend(rows)


@contextmanager
def stage(
    record: FieldRecord,
    run_id: str,
    name: str,
    condition_id: str = "",
    bytes_in: int = 0,
    n_items: int = 1,
) -> Generator[dict[str, int]]:
    """Time one stage and record wall, CPU, logical I/O and peak memory.

    The yielded dict lets the caller report ``bytes_out`` after the work.
    """
    process = psutil.Process()
    io_before = process.io_counters() if hasattr(process, "io_counters") else None
    cpu_before = time.process_time()
    start = time.perf_counter()
    counters: dict[str, int] = {"bytes_out": 0, "n_items": n_items}
    try:
        yield counters
    finally:
        wall = time.perf_counter() - start
        io_after = process.io_counters() if hasattr(process, "io_counters") else None
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak / (KB * KB) if os.uname().sysname == "Darwin" else peak / KB
        record.add(
            "benchmarks",
            {
                "run_id": run_id,
                "image_id": record.image_id,
                "stage": name,
                "condition_id": condition_id,
                "wall_s": wall,
                "cpu_s": time.process_time() - cpu_before,
                "bytes_in": bytes_in,
                "bytes_out": counters["bytes_out"],
                "n_items": counters["n_items"],
                "read_chars": getattr(io_after, "read_chars", 0)
                - getattr(io_before, "read_chars", 0),
                "write_chars": getattr(io_after, "write_chars", 0)
                - getattr(io_before, "write_chars", 0),
                "peak_rss_mb": peak_mb,
                "pid": os.getpid(),
            },
        )


def to_uint8(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """Scale an image between two intensities into 8 bits."""
    scaled = (image.astype(np.float64) - low) / max(high - low, 1.0)
    return np.clip(scaled * 255.0 + 0.5, 0, 255).astype(np.uint8)


def write_jpeg(array: np.ndarray, path: Path) -> int:
    """Write a JPEG preview atomically and return its size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    Image.fromarray(array).save(temporary, format="JPEG", quality=JPEG_QUALITY)
    temporary.replace(path)
    return path.stat().st_size


@dataclass
class RunContext:
    """Read-only inputs shared by every worker process."""

    config: Config
    paths: DataPaths
    run_id: str
    table: pd.DataFrame
    illumination: dict[str, np.ndarray]
    segmenters: dict[str, autosegment.AutoSegmentResult]
    apr_configs: list[aprmod.AprConfig]
    output_root: Path
    write_previews: bool = True
    write_apr_files: bool = True
    particle_levels: bool = True
    skip_features: bool = False
    skip_apr_features: bool = False
    apr_feature_fields: frozenset[str] | None = None
    skip_independent_segmentation: bool = False
    channels: list[str] = field(default_factory=list)


_CONTEXT: RunContext | None = None


def _artifact(
    record: FieldRecord,
    ctx: RunContext,
    kind: str,
    path: Path,
    image_id: str,
    representation_id: str,
    channel: str = "",
    **params: object,
) -> None:
    """Record a stored artifact with its size and checksum."""
    record.add(
        "image_artifacts",
        {
            "artifact_id": f"{kind}:{path.stem}:{representation_id}",
            "image_id": image_id,
            "representation_id": representation_id,
            "kind": kind,
            "channel": channel,
            "path": str(path.relative_to(ctx.output_root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "parameters": json.dumps(params, sort_keys=True, default=str),
        },
    )


def _write_features(
    record: FieldRecord,
    ctx: RunContext,
    out: features.FieldFeatures,
    condition_id: str,
    image_id: str,
    run_id: str,
    border_ids: set[int],
) -> None:
    """Write per-scope and image-level feature tables and record them."""
    for scope, frame in out.objects.items():
        path = (
            ctx.output_root / "features" / condition_id / scope / f"{image_id}.parquet"
        )
        with stage(
            record, run_id, "warehouse_write_features", condition_id
        ) as counters:
            counters["bytes_out"] = features.write_parquet(
                features.to_parquet_frame(frame, condition_id, image_id, border_ids),
                path,
            )
        _artifact(
            record,
            ctx,
            "features",
            path,
            image_id,
            condition_id,
            scope=scope,
            rows=len(frame),
            columns=frame.shape[1],
        )
    image_frame = pd.DataFrame(
        [{"condition_id": condition_id, "image_id": image_id, **out.image}]
    )
    path = ctx.output_root / "features" / condition_id / "Image" / f"{image_id}.parquet"
    features.write_parquet(image_frame, path)
    _artifact(
        record,
        ctx,
        "features",
        path,
        image_id,
        condition_id,
        scope="Image",
        rows=1,
        columns=image_frame.shape[1],
    )
    for name, seconds in out.seconds.items():
        record.add(
            "benchmarks",
            {
                "run_id": run_id,
                "image_id": image_id,
                "stage": f"features_{name}",
                "condition_id": condition_id,
                "wall_s": seconds,
                "cpu_s": seconds,
                "bytes_in": 0,
                "bytes_out": 0,
                "n_items": sum(len(f) for f in out.objects.values()) // 3,
                "read_chars": 0,
                "write_chars": 0,
                "peak_rss_mb": 0.0,
                "pid": os.getpid(),
            },
        )
    for failure in out.failures:
        record.add(
            "failures",
            {
                "image_id": image_id,
                "condition_id": condition_id,
                **failure,
                "run_id": run_id,
            },
        )


def _previews(
    record: FieldRecord,
    ctx: RunContext,
    raw: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    image_id: str,
) -> None:
    """Write per-channel JPEGs, a composite and segmentation overlays."""
    well = image_id.split("__")[1]
    folder = ctx.output_root / "jpeg" / well
    scaled: dict[str, np.ndarray] = {}
    for name, image in raw.items():
        low, high = np.percentile(image, PREVIEW_PERCENTILES)
        scaled[name] = to_uint8(image, float(low), float(high))
        path = folder / f"{image_id}__{name}.jpg"
        with stage(
            record, ctx.run_id, "jpeg_encode", DENSE, bytes_in=image.nbytes
        ) as counters:
            counters["bytes_out"] = write_jpeg(scaled[name], path)
        _artifact(
            record,
            ctx,
            "jpeg_preview",
            path,
            image_id,
            DENSE,
            name,
            quality=JPEG_QUALITY,
            low=float(low),
            high=float(high),
            percentiles=PREVIEW_PERCENTILES,
            height=image.shape[0],
            width=image.shape[1],
        )
    blank = np.zeros(next(iter(scaled.values())).shape, dtype=np.uint8)

    def plane(name: str) -> np.ndarray:
        return scaled.get(name, blank)

    composite = np.stack(
        [
            np.maximum(plane("Mito"), plane("AGP")),
            np.maximum.reduce([plane("ER"), plane("AGP"), plane("RNA")]),
            plane("DNA"),
        ],
        axis=-1,
    ).astype(np.uint8)
    path = folder / f"{image_id}__composite.jpg"
    write_jpeg(composite, path)
    _artifact(
        record,
        ctx,
        "jpeg_preview",
        path,
        image_id,
        DENSE,
        "composite",
        quality=JPEG_QUALITY,
        mapping="R=max(Mito,AGP) G=max(ER,AGP,RNA) B=DNA",
    )
    for scope, channel in (("Nuclei", "DNA"), ("Cells", "AGP")):
        if channel in scaled:
            overlay = cp.preview_segmentation(
                labels[scope], scaled[channel].astype(np.float64)
            )
            path = folder / f"{image_id}__overlay_{scope}.jpg"
            write_jpeg(overlay, path)
            _artifact(
                record,
                ctx,
                "jpeg_overlay",
                path,
                image_id,
                DENSE,
                channel,
                scope=scope,
                quality=JPEG_QUALITY,
            )


def process_field(image_id: str) -> FieldRecord:
    """Run the whole workflow for one field.

    Conditions: A (dense, automatic segmentation), B (APR-reconstructed, A's
    masks) and C (APR-reconstructed, independent automatic segmentation) for
    each APR setting. Feature tables are written as Parquet; everything else
    is returned as table rows. Failures are recorded, never silently dropped.
    """
    ctx = _CONTEXT
    if ctx is None:
        raise RuntimeError("worker context is not set")
    row = ctx.table.set_index("image_id").loc[image_id].to_dict()
    row["image_id"] = image_id
    record = FieldRecord(image_id=image_id)
    run_id = ctx.run_id
    pixel_size = float(ctx.config["dataset"]["pixel_size_um"])
    fcfg = ctx.config["features"]
    feature_args = {
        "texture_scales": tuple(fcfg["texture_scales"]),
        "neighbor_distance": int(fcfg["neighbor_distance"]),
        "granularity_length": int(fcfg["granularity_spectrum"]),
        "radial_bins": int(fcfg["radial_bins"]),
    }
    started = time.perf_counter()
    try:
        with stage(record, run_id, "source_read", DENSE) as counters:
            field_read = data.read_field(row, ctx.channels)
            counters["bytes_out"] = 0
        record.add(
            "benchmarks",
            {
                "run_id": run_id,
                "image_id": image_id,
                "stage": "source_read_bytes",
                "condition_id": DENSE,
                "wall_s": field_read.seconds,
                "cpu_s": 0.0,
                "bytes_in": field_read.bytes_read,
                "bytes_out": 0,
                "n_items": len(ctx.channels),
                "read_chars": 0,
                "write_chars": 0,
                "peak_rss_mb": 0.0,
                "pid": os.getpid(),
            },
        )
        raw = field_read.images

        # dense representation: quality, correction, segmentation, features
        with stage(record, run_id, "illumination_correction", DENSE):
            dense = {
                n: data.illumination_correct(raw[n], ctx.illumination[n])
                for n in ctx.channels
            }
        with stage(record, run_id, "quality_assessment", DENSE):
            q = quality.measure_quality(raw, image_id, DENSE)
        record.extend("image_quality", q.rows)
        record.add(
            "quality_gate",
            {
                "image_id": image_id,
                "representation_id": DENSE,
                "status": q.gate_status,
                "reasons": q.gate_reasons,
            },
        )
        with stage(record, run_id, "segmentation", "A_dense") as counters:
            labels_a, seg_stats, seg_seconds = segmentation.segment_field(
                ctx.segmenters["seg_dense"], dense, image_id, pixel_size
            )
            counters["n_items"] = int(labels_a["Nuclei"].max())
        mask_path = (
            ctx.output_root
            / "masks"
            / "seg_dense"
            / image_id.split("__")[1]
            / f"{image_id}.npz"
        )
        with stage(record, run_id, "mask_write", "A_dense") as counters:
            segmentation.save_masks(mask_path, labels_a)
            counters["bytes_out"] = mask_path.stat().st_size
        _artifact(
            record,
            ctx,
            "mask",
            mask_path,
            image_id,
            "seg_dense",
            scopes="Nuclei,Cells,Cytoplasm",
            dtype="uint16",
        )
        record.add(
            "segmentation_field",
            {
                "image_id": image_id,
                "segmentation_id": "seg_dense",
                "seconds": seg_seconds,
                **seg_stats,
            },
        )
        record.extend(
            "objects",
            segmentation.object_table(
                labels_a,
                image_id,
                "seg_dense",
                str(mask_path.relative_to(ctx.output_root)),
            ),
        )
        if ctx.write_previews:
            _previews(record, ctx, raw, labels_a, image_id)
        if not ctx.skip_features:
            with stage(record, run_id, "feature_extraction", "A_dense"):
                fa = features.extract_features(
                    dense, labels_a, image_id, **feature_args
                )
            _write_features(
                record,
                ctx,
                fa,
                "A_dense",
                image_id,
                run_id,
                segmentation.border_touching(labels_a["Nuclei"]),
            )

        # storage baselines for the dense data
        for name in ctx.channels:
            size, seconds = aprmod.lossless_dense_bytes(raw[name])
            enc0 = aprmod.encode(raw[name], 0)
            record.add(
                "storage_baselines",
                {
                    "image_id": image_id,
                    "channel": name,
                    "raw_bytes": int(raw[name].nbytes),
                    "source_tiff_bytes": Path(str(row[f"path_{name}"])).stat().st_size,
                    "lossless_dense_bytes": size,
                    "lossless_dense_seconds": seconds,
                    "apr_lossless_bytes": len(enc0.data),
                    "apr_lossless_particles": enc0.particles,
                    "apr_lossless_encode_seconds": enc0.encode_seconds,
                },
            )

        # APR conditions
        for apr_cfg in ctx.apr_configs:
            _process_apr(
                record, ctx, raw, labels_a, row, apr_cfg, feature_args, pixel_size
            )
    except Exception as error:
        detail = traceback.format_exc().strip().splitlines()[-6:]
        record.add(
            "failures",
            {
                "image_id": image_id,
                "condition_id": "",
                "stage": "process_field",
                "error": f"{type(error).__name__}: {error}",
                "traceback": " | ".join(detail),
                "run_id": run_id,
            },
        )
        record.add(
            "field_status",
            {
                "image_id": image_id,
                "status": "failed",
                "seconds": time.perf_counter() - started,
            },
        )
        return record
    record.add(
        "field_status",
        {
            "image_id": image_id,
            "status": "ok",
            "seconds": time.perf_counter() - started,
        },
    )
    return record


def _process_apr(  # noqa: PLR0915
    record: FieldRecord,
    ctx: RunContext,
    raw: dict[str, np.ndarray],
    labels_a: dict[str, np.ndarray],
    row: dict[str, Any],
    apr_cfg: aprmod.AprConfig,
    feature_args: dict[str, Any],
    pixel_size: float,
) -> None:
    """Convert one field with one APR setting and run conditions B and C."""
    image_id = row["image_id"]
    run_id = ctx.run_id
    rep = apr_cfg.id
    well = image_id.split("__")[1]
    restored: dict[str, np.ndarray] = {}
    for name in ctx.channels:
        with stage(
            record, run_id, "apr_encode", rep, bytes_in=raw[name].nbytes
        ) as counters:
            encoded = aprmod.encode(raw[name], apr_cfg.tolerance)
            counters["bytes_out"] = len(encoded.data)
        with stage(
            record, run_id, "apr_reconstruct", rep, bytes_in=len(encoded.data)
        ) as counters:
            restored[name], _ = aprmod.decode(encoded.data)
            counters["bytes_out"] = restored[name].nbytes
        metrics = aprmod.reconstruction_metrics(raw[name], restored[name])
        record.add(
            "apr_fidelity",
            {
                "image_id": image_id,
                "apr_id": rep,
                "tolerance": apr_cfg.tolerance,
                "channel": name,
                "particles": encoded.particles,
                "apr_bytes": len(encoded.data),
                "raw_bytes": int(raw[name].nbytes),
                "encode_seconds": encoded.encode_seconds,
                **metrics,
            },
        )
        if ctx.particle_levels:
            for side, (count, area) in aprmod.particle_levels(encoded.data).items():
                record.add(
                    "apr_levels",
                    {
                        "image_id": image_id,
                        "apr_id": rep,
                        "channel": name,
                        "side": side,
                        "particles": count,
                        "pixels": area,
                    },
                )
        if ctx.write_apr_files:
            path = ctx.output_root / "apr" / rep / well / f"{image_id}__{name}.cpa-apr"
            path.parent.mkdir(parents=True, exist_ok=True)
            with stage(
                record, run_id, "apr_serialize", rep, bytes_in=len(encoded.data)
            ) as counters:
                temporary = path.with_name(path.name + ".tmp")
                temporary.write_bytes(encoded.data)
                temporary.replace(path)
                counters["bytes_out"] = len(encoded.data)
            _artifact(
                record,
                ctx,
                "apr",
                path,
                image_id,
                rep,
                name,
                tolerance=apr_cfg.tolerance,
                particles=encoded.particles,
                encoding="cpa-apr-v1",
                shape=list(raw[name].shape),
            )
    with stage(record, run_id, "quality_assessment", rep):
        q = quality.measure_quality(restored, image_id, rep)
    record.extend("image_quality", q.rows)
    record.add(
        "quality_gate",
        {
            "image_id": image_id,
            "representation_id": rep,
            "status": q.gate_status,
            "reasons": q.gate_reasons,
        },
    )
    with stage(record, run_id, "illumination_correction", rep):
        corrected = {
            n: data.illumination_correct(restored[n], ctx.illumination[n])
            for n in ctx.channels
        }
    if ctx.skip_features or ctx.skip_apr_features:
        return
    if ctx.apr_feature_fields is not None and image_id not in ctx.apr_feature_fields:
        return
    cond_b = f"B_{rep}"
    with stage(record, run_id, "feature_extraction", cond_b):
        fb = features.extract_features(corrected, labels_a, image_id, **feature_args)
    _write_features(
        record,
        ctx,
        fb,
        cond_b,
        image_id,
        run_id,
        segmentation.border_touching(labels_a["Nuclei"]),
    )
    if ctx.skip_independent_segmentation:
        return
    seg_id = f"seg_{rep}"
    cond_c = f"C_{rep}"
    with stage(record, run_id, "segmentation", cond_c) as counters:
        labels_c, seg_stats, seg_seconds = segmentation.segment_field(
            ctx.segmenters[seg_id], corrected, image_id, pixel_size
        )
        counters["n_items"] = int(labels_c["Nuclei"].max())
    mask_path = ctx.output_root / "masks" / seg_id / well / f"{image_id}.npz"
    segmentation.save_masks(mask_path, labels_c)
    _artifact(
        record,
        ctx,
        "mask",
        mask_path,
        image_id,
        seg_id,
        scopes="Nuclei,Cells,Cytoplasm",
        dtype="uint16",
    )
    record.add(
        "segmentation_field",
        {
            "image_id": image_id,
            "segmentation_id": seg_id,
            "seconds": seg_seconds,
            **seg_stats,
        },
    )
    record.extend(
        "objects",
        segmentation.object_table(
            labels_c, image_id, seg_id, str(mask_path.relative_to(ctx.output_root))
        ),
    )
    with stage(record, run_id, "feature_extraction", cond_c):
        fc = features.extract_features(corrected, labels_c, image_id, **feature_args)
    _write_features(
        record,
        ctx,
        fc,
        cond_c,
        image_id,
        run_id,
        segmentation.border_touching(labels_c["Nuclei"]),
    )


def _worker(image_id: str) -> tuple[str, float, str]:
    """Process one field, store its record atomically, and report status."""
    ctx = _CONTEXT
    if ctx is None:
        raise RuntimeError("worker context is not set")
    start = time.perf_counter()
    record = process_field(image_id)
    done_dir = ctx.output_root / "runs" / ctx.run_id / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    final = done_dir / f"{image_id}.json"
    temporary = final.with_name(final.name + ".tmp")
    temporary.write_text(
        json.dumps(
            {"image_id": image_id, "tables": record.tables}, default=_json_default
        )
    )
    temporary.replace(final)
    status = record.tables["field_status"][0]["status"]
    return image_id, time.perf_counter() - start, status


def _json_default(value: object) -> object:
    """Convert NumPy scalars for JSON."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")


def pending_fields(
    output_root: Path, run_id: str, image_ids: list[str], retry_failed: bool = True
) -> list[str]:
    """Fields without a completed record (and, optionally, failed ones)."""
    done_dir = output_root / "runs" / run_id / "done"
    pending = []
    for image_id in image_ids:
        marker = done_dir / f"{image_id}.json"
        if not marker.exists():
            pending.append(image_id)
        elif retry_failed:
            status = json.loads(marker.read_text())["tables"]["field_status"][0][
                "status"
            ]
            if status != "ok":
                pending.append(image_id)
    return pending


def run_fields(
    ctx: RunContext, image_ids: list[str], workers: int, log: Path | None = None
) -> dict[str, int]:
    """Process fields with a pool of worker processes. Safe to rerun.

    Args:
        ctx: Shared run inputs.
        image_ids: Fields to process (completed ones are skipped).
        workers: Number of worker processes.
        log: Optional progress log path.

    Returns:
        Counts of completed, failed and skipped fields.
    """
    global _CONTEXT  # noqa: PLW0603
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ.setdefault(variable, "1")
    todo = pending_fields(ctx.output_root, ctx.run_id, image_ids)
    counts = {
        "requested": len(image_ids),
        "skipped": len(image_ids) - len(todo),
        "ok": 0,
        "failed": 0,
    }
    _CONTEXT = ctx
    start = time.perf_counter()
    handle = log.open("a") if log else None
    try:
        mp = multiprocessing.get_context("fork")
        with mp.Pool(processes=workers, maxtasksperchild=40) as pool:
            for index, (image_id, seconds, status) in enumerate(
                pool.imap_unordered(_worker, todo), start=1
            ):
                counts["ok" if status == "ok" else "failed"] += 1
                elapsed = time.perf_counter() - start
                eta = elapsed / index * (len(todo) - index)
                stamp = time.strftime("%H:%M:%S")
                line = (
                    f"{stamp} {index}/{len(todo)} {image_id} {status} {seconds:.1f}s "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s"
                )
                if handle:
                    handle.write(line + "\n")
                    handle.flush()
    finally:
        if handle:
            handle.close()
    return counts
