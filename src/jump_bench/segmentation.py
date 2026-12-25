"""CP-Anywhere AutoSegment: tune on a sample of fields, apply to all."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from cp_anywhere import autosegment

from jump_bench.quality import PERMISSIVE_PROFILE

if TYPE_CHECKING:
    from pathlib import Path

SCOPES = ("Nuclei", "Cells", "Cytoplasm")


def select_tuning_fields(
    table: pd.DataFrame,
    wells_meta: pd.DataFrame,
    count: int,
    control_jcp: str,
    seed: int,
) -> list[str]:
    """Pick a reproducible sample of fields to tune segmentation on.

    About a quarter of the sample comes from negative-control wells. The rest is
    spread evenly over the plate rows, because intensity differs by row on this
    plate (a sample that misses the dim rows tunes thresholds that fail there).
    Each well contributes one random site and wells are not reused.

    Args:
        table: Output of ``load_image_table``.
        wells_meta: Table with ``well`` and ``jcp2022`` columns.
        count: Number of fields to select.
        control_jcp: Negative-control perturbation identifier.
        seed: Random seed.

    Returns:
        Sorted image identifiers.
    """
    rng = np.random.default_rng(seed)
    meta = wells_meta.set_index("well")["jcp2022"]
    wells = sorted(table["well"].unique())
    controls = [w for w in wells if meta.get(w) == control_jcp]
    others = [w for w in wells if meta.get(w) != control_jcp]
    n_control = min(len(controls), max(1, count // 4)) if controls else 0
    chosen = (
        [str(w) for w in rng.choice(controls, size=n_control, replace=False)]
        if n_control
        else []
    )
    # spread the rest evenly over plate rows so every row is represented
    by_row: dict[str, list[str]] = {}
    for well in others:
        by_row.setdefault(well[0], []).append(well)
    for row_wells in by_row.values():
        rng.shuffle(row_wells)
    rows = sorted(by_row)
    index = 0
    while len(chosen) < min(count, len(wells)) and any(by_row.values()):
        row = rows[index % len(rows)]
        index += 1
        if by_row[row]:
            chosen.append(by_row[row].pop())
    selected: list[str] = []
    for well in chosen:
        ids = sorted(table.loc[table["well"] == well, "image_id"])
        selected.append(str(rng.choice(ids)))
    if len(selected) < count:
        remaining = sorted(set(table["image_id"]) - set(selected))
        extra = rng.choice(
            remaining, size=min(len(remaining), count - len(selected)), replace=False
        )
        selected += [str(v) for v in extra]
    return sorted(selected)


@dataclass
class TuneRecord:
    """The outcome and cost of one AutoSegment search."""

    result: autosegment.AutoSegmentResult
    seconds: float
    fields: list[str]


def tune(
    images: dict[str, dict[str, np.ndarray]],
    nuclei_channel: str,
    cells_channel: str,
    pixel_size_um: float,
    trials: int,
    seed: int,
) -> TuneRecord:
    """Search for nuclei and cell segmentation settings on the sampled fields."""
    start = time.perf_counter()
    result = autosegment.auto(
        images,
        channels={"nuclei": nuclei_channel, "cells": cells_channel},
        quality_profile=PERMISSIVE_PROFILE,
        pipelines=["classical"],
        trials=trials,
        seed=seed,
        pixel_size_um=pixel_size_um,
        review_mode="optional",
    )
    return TuneRecord(
        result=result, seconds=time.perf_counter() - start, fields=sorted(images)
    )


def describe_run(record: TuneRecord, segmentation_id: str) -> dict[str, object]:
    """Flatten an AutoSegment result into one ``segmentation_runs`` row."""
    result = record.result
    parameters = {
        k: getattr(v, "value", v)
        for k, v in dict(result.selected_parameters or {}).items()
    }
    size = result.size
    return {
        "segmentation_id": segmentation_id,
        "pipeline": result.selected_pipeline_name,
        "status": result.status,
        "parameters": str(parameters),
        "typical_diameter_um": getattr(size, "typical_diameter_um", None),
        "size_source": getattr(size, "source", None),
        "tuning_fields": len(record.fields),
        "tuning_seconds": record.seconds,
        "evaluations": len(result.evaluations),
    }


def segment_field(
    result: autosegment.AutoSegmentResult,
    corrected: dict[str, np.ndarray],
    image_id: str,
    pixel_size_um: float,
) -> tuple[dict[str, np.ndarray], dict[str, float], float]:
    """Apply tuned settings to one field.

    Returns:
        Label arrays by scope, per-scope statistics flattened to
        ``{scope_stat: value}``, and the runtime in seconds.
    """
    start = time.perf_counter()
    outcome = result.segment({image_id: corrected}, pixel_size_um=pixel_size_um)[
        image_id
    ]
    seconds = time.perf_counter() - start
    labels = {
        "Nuclei": np.ascontiguousarray(outcome.nuclei, dtype=np.uint32),
        "Cells": np.ascontiguousarray(outcome.cells, dtype=np.uint32),
        "Cytoplasm": np.ascontiguousarray(outcome.cytoplasm, dtype=np.uint32),
    }
    stats = {
        f"{scope}_{key}": float(value)
        for scope, values in outcome.stats.items()
        for key, value in values.items()
    }
    return labels, stats, seconds


def border_touching(labels: np.ndarray) -> set[int]:
    """Object IDs with a pixel on the image border."""
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return {int(v) for v in np.unique(edge) if v}


def object_table(
    labels: dict[str, np.ndarray],
    image_id: str,
    segmentation_id: str,
    mask_path: str,
) -> list[dict[str, object]]:
    """Identity, size and bounding box of every object, with its mask reference."""
    rows: list[dict[str, object]] = []
    for scope, plane in labels.items():
        ids = np.unique(plane[plane > 0])
        touching = border_touching(plane)
        counts = np.bincount(plane.ravel())
        ys, xs = np.nonzero(plane)
        order = np.argsort(plane[ys, xs], kind="stable")
        sorted_ids = plane[ys, xs][order]
        sorted_y, sorted_x = ys[order], xs[order]
        starts = np.searchsorted(sorted_ids, ids, side="left")
        ends = np.searchsorted(sorted_ids, ids, side="right")
        for object_id, lo, hi in zip(ids, starts, ends, strict=True):
            oy, ox = sorted_y[lo:hi], sorted_x[lo:hi]
            rows.append(
                {
                    "object_uid": f"{image_id}:{scope}:{int(object_id)}",
                    "segmentation_id": segmentation_id,
                    "image_id": image_id,
                    "compartment": scope,
                    "object_id": int(object_id),
                    "area_px": int(counts[object_id]),
                    "center_y": float(oy.mean()),
                    "center_x": float(ox.mean()),
                    "bbox_min_y": int(oy.min()),
                    "bbox_max_y": int(oy.max()) + 1,
                    "bbox_min_x": int(ox.min()),
                    "bbox_max_x": int(ox.max()) + 1,
                    "touches_border": int(object_id) in touching,
                    "mask_path": mask_path,
                },
            )
    return rows


def save_masks(path: Path, labels: dict[str, np.ndarray]) -> None:
    """Write lossless label images as one compressed NPZ (uint16 when it fits)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = {}
    for scope, plane in labels.items():
        dtype = np.uint16 if plane.max() <= np.iinfo(np.uint16).max else np.uint32
        packed[scope] = plane.astype(dtype)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **packed)  # ty: ignore[invalid-argument-type]
    temporary.replace(path)


def load_masks(path: Path) -> dict[str, np.ndarray]:
    """Read label images written by :func:`save_masks` as uint32."""
    with np.load(path) as handle:
        return {scope: handle[scope].astype(np.uint32) for scope in handle.files}
