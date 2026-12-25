"""Performance benchmarks: storage, worker scaling, image size, instrumentation."""

from __future__ import annotations

import io
import os
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import cp_anywhere as cp
import numpy as np
import pandas as pd
import tifffile

from jump_bench import apr as aprmod
from jump_bench import data, features, pipeline, quality, segmentation, workflow
from jump_bench.config import Config, DataPaths, channel_names

S3_URL = "https://{bucket}.s3.amazonaws.com/{key}"
MB = 1e6
DOWNLOAD_TIMEOUT = 120


def drop_page_cache(path: Path) -> None:
    """Ask the kernel to forget cached pages of a file (best effort cold read)."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(  # ty: ignore[unresolved-attribute]
            descriptor,
            0,
            0,
            os.POSIX_FADV_DONTNEED,  # ty: ignore[unresolved-attribute]
        )
    finally:
        os.close(descriptor)


def _record(
    pattern: str,
    cache: str,
    name: str,
    nbytes: int,
    read_s: float,
    decode_s: float,
    repeat: int,
) -> dict[str, Any]:
    return {
        "pattern": pattern,
        "cache": cache,
        "channel": name,
        "bytes": nbytes,
        "read_s": read_s,
        "decode_s": decode_s,
        "mb_per_s": nbytes / MB / read_s if read_s else float("nan"),
        "repeat": repeat,
    }


def read_local(
    path: Path, pattern: str, cache: str, name: str, repeat: int
) -> dict[str, Any]:
    """Read and decode one TIFF from a local or mounted path."""
    if cache == "cold":
        drop_page_cache(path)
    start = time.perf_counter()
    raw = path.read_bytes()
    read_s = time.perf_counter() - start
    start = time.perf_counter()
    tifffile.imread(io.BytesIO(raw))
    return _record(
        pattern, cache, name, len(raw), read_s, time.perf_counter() - start, repeat
    )


def read_s3(bucket: str, key: str, name: str, repeat: int) -> dict[str, Any]:
    """Fetch one TIFF directly from the public bucket and decode it in memory."""
    start = time.perf_counter()
    with urllib.request.urlopen(
        S3_URL.format(bucket=bucket, key=key), timeout=DOWNLOAD_TIMEOUT
    ) as response:
        raw = response.read()
    read_s = time.perf_counter() - start
    start = time.perf_counter()
    tifffile.imread(io.BytesIO(raw))
    return _record(
        "s3_direct", "n/a", name, len(raw), read_s, time.perf_counter() - start, repeat
    )


def subset_fields(table: pd.DataFrame, count: int, seed: int = 0) -> list[str]:
    """A fixed, reproducible subset of fields for every benchmark."""
    rng = np.random.default_rng(seed)
    ids = sorted(table["image_id"])
    return sorted(
        str(v) for v in rng.choice(ids, size=min(count, len(ids)), replace=False)
    )


def storage_access(
    config: Config, paths: DataPaths, scratch: Path, count: int, repeats: int
) -> pd.DataFrame:
    """Compare direct S3, Isilon (cold/warm) and local SSD (cold/warm) reads.

    Staging to SSD is timed separately from the reads that follow it.
    """
    table = data.load_image_table(config, paths)
    fields = subset_fields(table, count)
    indexed = table.set_index("image_id")
    channels = channel_names(config)
    rows: list[dict[str, Any]] = []
    staged: dict[tuple[str, str], Path] = {}
    stage_start = time.perf_counter()
    stage_bytes = 0
    for image_id in fields:
        for name in channels:
            source = Path(str(indexed.loc[image_id, f"path_{name}"]))
            target = scratch / "staged" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            stage_bytes += target.stat().st_size
            staged[(image_id, name)] = target
    staging = {
        "pattern": "ssd_staging_from_isilon",
        "cache": "n/a",
        "channel": "all",
        "bytes": stage_bytes,
        "read_s": time.perf_counter() - stage_start,
        "decode_s": 0.0,
        "repeat": 0,
    }
    staging["mb_per_s"] = stage_bytes / MB / staging["read_s"]
    rows.append(staging)
    prefix = config["dataset"]["prefix"]
    for repeat in range(1, repeats + 1):
        for image_id in fields:
            for name in channels:
                source = Path(str(indexed.loc[image_id, f"path_{name}"]))
                key = f"{prefix}/{source.relative_to(paths.raw).as_posix()}"
                rows.append(read_s3(config["dataset"]["bucket"], key, name, repeat))
                for cache in ("cold", "warm"):
                    rows.append(read_local(source, "isilon", cache, name, repeat))
                    rows.append(
                        read_local(
                            staged[(image_id, name)], "local_ssd", cache, name, repeat
                        )
                    )
    return pd.DataFrame(rows)


def representation_costs(
    config: Config, paths: DataPaths, count: int, repeats: int
) -> pd.DataFrame:
    """Time to load a plane from each representation (source TIFF, APR, lossless dense).

    This measures APR conversion and reuse costs on their own, in memory.
    """
    import zlib

    table = data.load_image_table(config, paths)
    fields = subset_fields(table, count)
    indexed = table.set_index("image_id")
    rows: list[dict[str, Any]] = []
    for image_id in fields:
        for name in channel_names(config):
            path = Path(str(indexed.loc[image_id, f"path_{name}"]))
            image = tifffile.imread(path)
            raw_bytes = path.read_bytes()
            flat = (
                np.ascontiguousarray(image, dtype="<u2").view(np.uint8).reshape(-1, 2)
            )
            packed = zlib.compress(np.ascontiguousarray(flat.T).tobytes(), 6)
            for repeat in range(1, repeats + 1):
                start = time.perf_counter()
                tifffile.imread(io.BytesIO(raw_bytes))
                rows.append(
                    {
                        "representation": "source_tiff_lzw",
                        "operation": "decode",
                        "seconds": time.perf_counter() - start,
                        "bytes": len(raw_bytes),
                        "repeat": repeat,
                    }
                )
                start = time.perf_counter()
                zlib.decompress(packed)
                rows.append(
                    {
                        "representation": "lossless_dense_deflate",
                        "operation": "decode",
                        "seconds": time.perf_counter() - start,
                        "bytes": len(packed),
                        "repeat": repeat,
                    }
                )
                for tolerance in [
                    0,
                    *(c.tolerance for c in aprmod.configs_from(config)),
                ]:
                    start = time.perf_counter()
                    encoded = aprmod.encode(image, tolerance)
                    encode_s = time.perf_counter() - start
                    start = time.perf_counter()
                    cp.decode_apr(encoded.data)
                    decode_s = time.perf_counter() - start
                    label = f"apr_tol{tolerance:03d}"
                    rows.append(
                        {
                            "representation": label,
                            "operation": "encode",
                            "seconds": encode_s,
                            "bytes": len(encoded.data),
                            "repeat": repeat,
                        }
                    )
                    rows.append(
                        {
                            "representation": label,
                            "operation": "decode",
                            "seconds": decode_s,
                            "bytes": len(encoded.data),
                            "repeat": repeat,
                        }
                    )
    return pd.DataFrame(rows)


def instrumentation_overhead(calls: int = 2000) -> dict[str, float]:
    """Cost of one instrumented stage with no work inside it."""
    record = pipeline.FieldRecord(image_id="overhead")
    start = time.perf_counter()
    for _ in range(calls):
        with pipeline.stage(record, "overhead", "noop"):
            pass
    elapsed = time.perf_counter() - start
    return {"calls": float(calls), "seconds_per_call": elapsed / calls}


def worker_scaling(
    config: Config,
    paths: DataPaths,
    scratch: Path,
    count: int,
    worker_counts: list[int],
    repeats: int,
) -> pd.DataFrame:
    """Throughput of the dense baseline condition across worker counts.

    Each repeat writes to a fresh run directory under ``scratch``. Wall-clock
    time covers the whole pool run (reads, quality, segmentation, features,
    writes). Repeat 1 of the first worker count reads from a cold cache.
    """
    table = data.load_image_table(config, paths)
    fields = subset_fields(table, count)
    rows: list[dict[str, Any]] = []
    for workers in worker_counts:
        for repeat in range(1, repeats + 1):
            run_id = f"scaling_w{workers:02d}_r{repeat}"
            ctx = workflow.build_context(
                config,
                paths,
                run_id,
                output_root=scratch / run_id,
                table=table,
                write_apr_files=False,
            )
            ctx.apr_configs = []
            ctx.particle_levels = False
            start = time.perf_counter()
            cpu_start = time.process_time()
            counts = pipeline.run_fields(ctx, fields, workers)
            wall = time.perf_counter() - start
            done = scratch / run_id / "runs" / run_id / "done"
            objects = 0
            peak = 0.0
            for path in done.glob("*.json"):
                import json

                payload = json.loads(path.read_text())["tables"]
                objects += sum(
                    1
                    for r in payload.get("objects", [])
                    if r["compartment"] == "Nuclei"
                )
                peak = max(
                    peak, *(b["peak_rss_mb"] for b in payload.get("benchmarks", []))
                )
            rows.append(
                {
                    "workers": workers,
                    "repeat": repeat,
                    "fields": len(fields),
                    "ok": counts["ok"],
                    "failed": counts["failed"],
                    "wall_s": wall,
                    "parent_cpu_s": time.process_time() - cpu_start,
                    "fields_per_s": len(fields) / wall,
                    "objects": objects,
                    "objects_per_s": objects / wall,
                    "peak_worker_rss_mb": peak,
                },
            )
            shutil.rmtree(scratch / run_id, ignore_errors=True)
    return pd.DataFrame(rows)


def image_size_scaling(
    config: Config, paths: DataPaths, sizes: list[int], count: int, repeats: int
) -> pd.DataFrame:
    """Per-stage cost versus image side length (center crops of real fields).

    Stages are timed one by one on the dense image: quality, segmentation and
    feature extraction. Objects per crop are recorded so cost can be read per
    object as well as per pixel.
    """
    table = data.load_image_table(config, paths)
    fields = subset_fields(table, count)
    indexed = table.set_index("image_id")
    illumination = data.load_illumination(config, paths)
    segmenter = workflow.load_segmenters(paths, config)["seg_dense"]
    channels = channel_names(config)
    pixel = float(config["dataset"]["pixel_size_um"])
    rows: list[dict[str, Any]] = []
    for image_id in fields:
        raw = data.read_field(indexed.loc[image_id].to_dict(), channels).images
        full = data.illumination_correct
        for side in sizes:
            for repeat in range(1, repeats + 1):
                height, width = raw[channels[0]].shape
                y0, x0 = (height - side) // 2, (width - side) // 2
                crop_raw = {
                    n: np.ascontiguousarray(a[y0 : y0 + side, x0 : x0 + side])
                    for n, a in raw.items()
                }
                crop_illum = {
                    n: np.ascontiguousarray(
                        illumination[n][y0 : y0 + side, x0 : x0 + side]
                    )
                    for n in channels
                }
                corrected = {n: full(crop_raw[n], crop_illum[n]) for n in channels}
                timings: dict[str, float] = {}
                start = time.perf_counter()
                quality.measure_quality(crop_raw, image_id, "dense")
                timings["quality"] = time.perf_counter() - start
                start = time.perf_counter()
                labels, _, _ = segmentation.segment_field(
                    segmenter, corrected, image_id, pixel
                )
                timings["segmentation"] = time.perf_counter() - start
                start = time.perf_counter()
                features.extract_features(corrected, labels, image_id)
                timings["features"] = time.perf_counter() - start
                for stage_name, seconds in timings.items():
                    rows.append(
                        {
                            "image_id": image_id,
                            "side_px": side,
                            "repeat": repeat,
                            "stage": stage_name,
                            "seconds": seconds,
                            "objects": int(labels["Nuclei"].max()),
                            "pixels": side * side * len(channels),
                        },
                    )
    return pd.DataFrame(rows)


def latency_summary(frame: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """Median, interquartile range, p95, p99 and max of a latency column."""
    grouped = frame.groupby(by)[value]
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "median": grouped.median(),
            "q25": grouped.quantile(0.25),
            "q75": grouped.quantile(0.75),
            "p95": grouped.quantile(0.95),
            "p99": grouped.quantile(0.99),
            "max": grouped.max(),
        },
    ).reset_index()
