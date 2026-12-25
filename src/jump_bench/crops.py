"""Object-level crops (JPEG, lossless TIFF and APR) for a subset of fields.

CP-Anywhere has no native APR cropping, so each APR crop is encoded from a
dense crop. The export call is timed per format so the cost of that step is
reported separately.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cp_anywhere as cp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from jump_bench import data, segmentation
from jump_bench.config import Config, DataPaths, channel_names

CROP_SCOPE = "Cells"
DEFAULT_FORMATS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("jpeg", {"jpeg_quality": 85}),
    ("tiff", {}),
    ("apr", {"apr_tolerance": 0}),
    ("apr", {"apr_tolerance": 64}),
    ("apr", {"apr_tolerance": 256}),
)


def format_label(image_format: str, options: dict[str, Any]) -> str:
    """Short, filesystem-safe name for one crop format and its settings."""
    if image_format == "apr":
        return f"apr_tol{int(options['apr_tolerance']):04d}"
    if image_format == "jpeg":
        return f"jpeg_q{int(options['jpeg_quality'])}"
    return image_format


def export_field_crops(
    raw: dict[str, np.ndarray],
    labels: np.ndarray,
    image_id: str,
    out_dir: Path,
    formats: tuple[tuple[str, dict[str, Any]], ...] = DEFAULT_FORMATS,
) -> list[dict[str, Any]]:
    """Write per-object crops of one field in every format and channel.

    Returns:
        Timing rows: one per format and channel with crop count and seconds.
    """
    result = cp.measure(
        {n: image.astype(np.float64) / 65535.0 for n, image in raw.items()},
        {CROP_SCOPE: labels},
        image_id=image_id,
        families=("object_size_shape",),
        size_shape_calculate_zernikes=False,
    )
    rows: list[dict[str, Any]] = []
    n_objects = int(len(np.unique(labels)) - (1 if (labels == 0).any() else 0))
    for image_format, options in formats:
        label = format_label(image_format, options)
        for channel, image in raw.items():
            path = out_dir / label / channel  # a directory of part files, one per call
            start = time.perf_counter()
            result.to_objects_parquet(
                path,
                images={channel: image},
                objects={CROP_SCOPE: labels},
                channels=[channel],
                image_format=image_format,
                if_exists="append",
                **options,
            )
            rows.append(
                {
                    "image_id": image_id,
                    "format": label,
                    "channel": channel,
                    "objects": n_objects,
                    "seconds": time.perf_counter() - start,
                }
            )
    return rows


def crop_index(out_dir: Path) -> pd.DataFrame:
    """One row per stored crop: object, channel, format, box and encoded bytes."""
    rows: list[pd.DataFrame] = []
    for path in sorted(out_dir.glob("*/*/*.parquet")):
        table = pq.read_table(path)
        image_columns = [
            c
            for c in table.column_names
            if c.startswith("image_") and c not in {"image_id"}
        ]
        if not image_columns:
            continue
        column = image_columns[0]
        frame = table.drop_columns(
            [column, "mask_rle"] if "mask_rle" in table.column_names else [column]
        ).to_pandas()
        frame["image_bytes"] = [len(v) for v in table.column(column).to_pylist()]
        if "mask_rle" in table.column_names:
            frame["mask_bytes"] = [len(v) for v in table.column("mask_rle").to_pylist()]
        frame["format"] = path.parent.parent.name
        frame["file"] = path.relative_to(out_dir).as_posix()
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def export_crops(
    config: Config,
    paths: DataPaths,
    image_ids: list[str],
    out_dir: Path,
    formats: tuple[tuple[str, dict[str, Any]], ...] = DEFAULT_FORMATS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export crops of the baseline-segmented cells for the given fields.

    Returns:
        ``(timings, index)`` where ``index`` lists every stored crop.
    """
    table = data.load_image_table(config, paths).set_index("image_id")
    channels = channel_names(config)
    timings: list[dict[str, Any]] = []
    for image_id in image_ids:
        raw = data.read_field(table.loc[image_id].to_dict(), channels).images
        well = image_id.split("__")[1]
        masks = segmentation.load_masks(
            paths.warehouse / "masks" / "seg_dense" / well / f"{image_id}.npz"
        )
        timings.extend(
            export_field_crops(raw, masks[CROP_SCOPE], image_id, out_dir, formats)
        )
    return pd.DataFrame(timings), crop_index(out_dir)
