"""Source image table, source manifest, and image loading for one JUMP plate."""

from __future__ import annotations

import hashlib
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import tifffile

from jump_bench.config import Config, DataPaths, channel_names

if TYPE_CHECKING:
    from collections.abc import Iterable

S3_HOST = "https://{bucket}.s3.amazonaws.com"
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
HASH_CHUNK = 8 * 1024 * 1024
LIST_PAGE = 1000
MAX_UINT16 = 65535.0
WELL_ROW_LETTERS = "ABCDEFGHIJKLMNOP"


def image_id_for(plate: str, well: str, site: int) -> str:
    """Stable identifier for one field of view."""
    return f"{plate}__{well}__s{site:02d}"


def source_key_to_local(url: str, prefix: str, raw_dir: Path) -> Path:
    """Map an ``s3://bucket/prefix/...`` URL to its path below ``raw``."""
    parsed = urllib.parse.urlparse(url)
    key = parsed.path.lstrip("/")
    if not key.startswith(prefix + "/"):
        raise ValueError(f"unexpected key outside {prefix}: {key}")
    return raw_dir / key[len(prefix) + 1 :]


def load_image_table(config: Config, paths: DataPaths) -> pd.DataFrame:
    """One row per field of view, with the local path of every channel.

    The JUMP ``load_data`` CSV lists each channel file per well and site.
    Brightfield columns are ignored: this experiment uses the five
    fluorescence channels.

    Args:
        config: Plate configuration.
        paths: Data root layout.

    Returns:
        A table with ``image_id``, ``well``, ``row``, ``col``, ``site`` and a
        ``path_<channel>`` column per channel.
    """
    dataset = config["dataset"]
    csv_path = paths.reference / config["reference"]["load_data_csv"]
    channels = channel_names(config)
    url_columns = {name: f"URL_Orig{name}" for name in channels}
    table = pd.read_csv(
        csv_path,
        usecols=[
            *url_columns.values(),
            "Metadata_Well",
            "Metadata_Site",
            "Metadata_Plate",
        ],
    )
    table = table[table["Metadata_Plate"] == dataset["plate"]]
    frame = pd.DataFrame(
        {
            "plate": table["Metadata_Plate"],
            "well": table["Metadata_Well"],
            "site": table["Metadata_Site"].astype(int),
        },
    )
    frame["row"] = frame["well"].str[0]
    frame["col"] = frame["well"].str[1:].astype(int)
    frame["image_id"] = [
        image_id_for(dataset["plate"], w, s)
        for w, s in zip(frame["well"], frame["site"], strict=True)
    ]
    for name in channels:
        frame[f"path_{name}"] = [
            str(source_key_to_local(url, dataset["prefix"], paths.raw))
            for url in table[url_columns[name]]
        ]
    frame = frame.sort_values(["well", "site"]).reset_index(drop=True)
    if frame["image_id"].duplicated().any():
        raise ValueError("duplicate image identifiers in the load_data table")
    return frame


@dataclass(frozen=True)
class FieldRead:
    """Channel arrays for one field and the cost of reading them."""

    images: dict[str, np.ndarray]
    bytes_read: int
    seconds: float


def read_field(
    row: pd.Series | dict[str, object], channels: Iterable[str]
) -> FieldRead:
    """Read the original uint16 TIFF of every channel for one field."""
    start = time.perf_counter()
    images: dict[str, np.ndarray] = {}
    total = 0
    for name in channels:
        path = Path(str(row[f"path_{name}"]))
        total += path.stat().st_size
        images[name] = tifffile.imread(path)
    return FieldRead(
        images=images, bytes_read=total, seconds=time.perf_counter() - start
    )


def load_illumination(config: Config, paths: DataPaths) -> dict[str, np.ndarray]:
    """Load the published per-channel illumination functions (float32)."""
    directory = paths.raw / config["illumination"]["directory"]
    plate = config["dataset"]["plate"]
    return {
        name: np.load(directory / f"{plate}_Illum{name}.npy")
        for name in channel_names(config)
    }


def illumination_correct(image: np.ndarray, function: np.ndarray) -> np.ndarray:
    """Scale a uint16 image to 0-1 and divide by its illumination function.

    This is what CellProfiler's ``CorrectIlluminationApply`` does in the JUMP
    pipeline: the image is rescaled by the dtype maximum first.
    """
    from cp_anywhere import apply_illumination

    scaled = np.ascontiguousarray(image, dtype=np.float64) / MAX_UINT16
    return np.ascontiguousarray(apply_illumination(scaled, function), dtype=np.float64)


def list_s3(bucket: str, prefix: str) -> pd.DataFrame:
    """List public S3 objects below ``prefix`` with size and ETag.

    Uses anonymous HTTPS ``ListObjectsV2`` so no AWS tooling is required.
    """
    base = S3_HOST.format(bucket=bucket)
    rows: list[dict[str, object]] = []
    token: str | None = None
    while True:
        query = {"list-type": "2", "prefix": prefix, "max-keys": str(LIST_PAGE)}
        if token:
            query["continuation-token"] = token
        url = f"{base}/?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            root = ET.fromstring(response.read())
        for item in root.findall(f"{S3_NS}Contents"):
            rows.append(
                {
                    "key": item.findtext(f"{S3_NS}Key"),
                    "size": int(item.findtext(f"{S3_NS}Size") or 0),
                    "etag": (item.findtext(f"{S3_NS}ETag") or "").strip('"'),
                },
            )
        if root.findtext(f"{S3_NS}IsTruncated") != "true":
            break
        token = root.findtext(f"{S3_NS}NextContinuationToken")
    return pd.DataFrame(rows, columns=["key", "size", "etag"])


def hash_file(path: Path) -> tuple[str, str, int]:
    """Return ``(sha256, md5, size)`` of a file in one pass."""
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return sha.hexdigest(), md5.hexdigest(), size


def build_source_manifest(
    config: Config,
    paths: DataPaths,
    table: pd.DataFrame,
    workers: int = 8,
) -> pd.DataFrame:
    """Compare every expected source file with S3 and record local checksums.

    The ETag of a single-part S3 object is its MD5, so a match proves the local
    copy equals the published object. Multipart ETags (containing ``-``) are
    marked ``etag_kind=multipart`` and only the size is compared.

    Args:
        config: Plate configuration.
        paths: Data root layout.
        table: Output of :func:`load_image_table`.
        workers: Threads used for hashing.

    Returns:
        One row per expected file with source key, sizes, ETag, checksums and a
        ``status`` of ``ok``, ``missing``, ``size_mismatch`` or ``etag_mismatch``.
    """
    dataset = config["dataset"]
    listing = list_s3(
        dataset["bucket"],
        f"{dataset['prefix']}/{dataset['source']}/images/{dataset['batch']}/",
    )
    listed = listing.set_index("key")
    prefix = dataset["prefix"]
    entries: list[dict[str, object]] = []
    for name in channel_names(config):
        for image_id, local in zip(
            table["image_id"], table[f"path_{name}"], strict=True
        ):
            local_path = Path(local)
            key = f"{prefix}/{local_path.relative_to(paths.raw).as_posix()}"
            entries.append(
                {
                    "image_id": image_id,
                    "channel": name,
                    "key": key,
                    "local_path": str(local_path),
                }
            )
    manifest = pd.DataFrame(entries)
    manifest["s3_size"] = manifest["key"].map(listed["size"])
    manifest["s3_etag"] = manifest["key"].map(listed["etag"])

    def check(local: str) -> tuple[str | None, str | None, int | None]:
        path = Path(local)
        if not path.exists():
            return None, None, None
        return hash_file(path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = list(pool.map(check, manifest["local_path"]))
    manifest["sha256"] = [h[0] for h in hashes]
    manifest["md5"] = [h[1] for h in hashes]
    manifest["local_size"] = [h[2] for h in hashes]
    manifest["etag_kind"] = [
        "multipart" if "-" in str(e) else "md5" for e in manifest["s3_etag"]
    ]
    manifest["status"] = [_status(r) for r in manifest.to_dict("records")]
    return manifest


def _status(record: dict[str, object]) -> str:
    """Classify one manifest row."""
    if record["local_size"] is None or pd.isna(record["local_size"]):
        return "missing"
    if pd.isna(record["s3_size"]):
        return "not_in_s3_listing"
    if int(record["local_size"]) != int(  # ty: ignore[invalid-argument-type]
        record["s3_size"]  # ty: ignore[invalid-argument-type]
    ):
        return "size_mismatch"
    if record["etag_kind"] == "md5" and record["md5"] != record["s3_etag"]:
        return "etag_mismatch"
    return "ok"


def summarize_manifest(manifest: pd.DataFrame, expected: int) -> dict[str, object]:
    """Completeness summary used as the gate before processing."""
    counts = manifest["status"].value_counts().to_dict()
    return {
        "expected_files": expected,
        "listed_files": len(manifest),
        "status_counts": counts,
        "complete": len(manifest) == expected and set(counts) == {"ok"},
        "total_bytes": int(manifest["local_size"].fillna(0).sum()),
    }
