"""Compare two runs of the benchmark, for example before and after an upgrade.

Everything here reads tables that the analysis already wrote, plus the per-field
feature files of a sample of fields. Nothing is recomputed.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from jump_bench import morphem
from jump_bench.config import DataPaths

SCOPES = ("Image", "Nuclei", "Cells", "Cytoplasm")
FAMILIES = (
    "AreaShape",
    "Intensity",
    "Texture",
    "Granularity",
    "Correlation",
    "RadialDistribution",
    "Location",
    "Neighbors",
    "Count",
)
STAGE_KEYS = ["stage"]


def family(feature: str) -> str:
    """Feature family from a per-field column name such as ``Texture_Contrast_DNA``."""
    head = feature.split("_", maxsplit=1)[0]
    return head if head in FAMILIES else "other"


def compare_stage_times(previous: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Total seconds per stage in both runs and the ratio previous / current.

    Wall time depends on how busy the machine was. CPU time is steadier, so both
    ratios are given. Stages are summed over conditions.
    """

    def total(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.groupby(STAGE_KEYS).agg(
            calls=("calls", "sum"),
            wall_s=("total_wall_s", "sum"),
            cpu_s=("total_cpu_s", "sum"),
        )

    both = total(previous).join(
        total(current), how="outer", lsuffix="_prev", rsuffix="_cur"
    )
    both["wall_per_call_prev"] = both["wall_s_prev"] / both["calls_prev"]
    both["wall_per_call_cur"] = both["wall_s_cur"] / both["calls_cur"]
    both["cpu_per_call_prev"] = both["cpu_s_prev"] / both["calls_prev"]
    both["cpu_per_call_cur"] = both["cpu_s_cur"] / both["calls_cur"]
    both["wall_speedup"] = both["wall_per_call_prev"] / both["wall_per_call_cur"]
    both["cpu_speedup"] = both["cpu_per_call_prev"] / both["cpu_per_call_cur"]
    return both.sort_values("wall_s_prev", ascending=False).reset_index()


def compare_metrics(
    previous: pd.DataFrame,
    current: pd.DataFrame,
    columns: Sequence[str] = (
        "median_replicate_correlation",
        "percent_replicating",
        "replicate_map",
        "target_map",
        "n_features",
        "n_wells",
    ),
) -> pd.DataFrame:
    """Profile metrics side by side for every pipeline and feature set."""
    keys = ["pipeline", "feature_set"]
    left = previous[[*keys, *columns]]
    right = current[[*keys, *columns]]
    merged = left.merge(right, on=keys, how="outer", suffixes=("_prev", "_cur"))
    for column in columns:
        merged[f"{column}_change"] = merged[f"{column}_cur"] - merged[f"{column}_prev"]
    return merged


def compare_decisions(previous: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Verdict rows of both runs side by side (one row per APR condition)."""
    keep = [
        "condition",
        "median_feature_pearson",
        "percent_replicating",
        "median_replicate_correlation",
        "replicate_map",
        "storage_ratio_vs_lossless_dense",
        "pass_fidelity",
        "pass_storage",
    ]
    left = previous[[c for c in keep if c in previous.columns]]
    right = current[[c for c in keep if c in current.columns]]
    return left.merge(right, on="condition", how="outer", suffixes=("_prev", "_cur"))


def _read_scope(
    root: Path, condition: str, scope: str, ids: Sequence[str]
) -> pd.DataFrame:
    frames = []
    for image_id in ids:
        path = root / "features" / condition / scope / f"{image_id}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def feature_differences(
    previous_root: Path,
    current_root: Path,
    image_ids: Sequence[str],
    conditions: Sequence[str],
) -> pd.DataFrame:
    """Feature by feature differences for the same fields in two warehouses.

    One row per condition, scope and feature, with the largest absolute and
    relative difference over all objects, and whether every value is identical.
    ``root`` is the warehouse folder of each run.
    """
    rows = []
    for condition in conditions:
        for scope in SCOPES:
            a = _read_scope(previous_root, condition, scope, image_ids)
            b = _read_scope(current_root, condition, scope, image_ids)
            if a.empty or b.empty:
                continue
            keys = ["image_id"] if scope == "Image" else ["image_id", "object_id"]
            a = a.sort_values(keys).reset_index(drop=True)
            b = b.sort_values(keys).reset_index(drop=True)
            if len(a) != len(b) or not a[keys].equals(b[keys]):
                rows.append(
                    {
                        "condition": condition,
                        "scope": scope,
                        "feature": "(objects)",
                        "family": "objects",
                        "identical": False,
                        "max_abs_difference": np.nan,
                        "max_relative_difference": np.nan,
                        "note": f"{len(a)} against {len(b)} rows",
                    }
                )
                continue
            columns = [
                c
                for c in a.columns
                if c in b.columns
                and c not in keys
                and pd.api.types.is_float_dtype(a[c])
            ]
            x = a[columns].to_numpy(dtype=np.float64)
            y = b[columns].to_numpy(dtype=np.float64)
            with np.errstate(all="ignore"):
                delta = np.abs(x - y)
                scale = np.maximum(np.abs(x), 1e-12)
                abs_max = np.where(
                    np.isnan(delta).all(axis=0), 0.0, np.nanmax(delta, axis=0)
                )
                rel_max = np.where(
                    np.isnan(delta).all(axis=0), 0.0, np.nanmax(delta / scale, axis=0)
                )
            same = np.array(
                [
                    np.array_equal(x[:, i], y[:, i], equal_nan=True)
                    for i in range(len(columns))
                ]
            )
            rows.extend(
                {
                    "condition": condition,
                    "scope": scope,
                    "feature": name,
                    "family": family(name),
                    "identical": bool(same[i]),
                    "max_abs_difference": float(abs_max[i]),
                    "max_relative_difference": float(rel_max[i]),
                    "note": "",
                }
                for i, name in enumerate(columns)
            )
    return pd.DataFrame(rows)


def summarize_feature_differences(differences: pd.DataFrame) -> pd.DataFrame:
    """Per feature family: share of identical features and the worst difference."""
    if differences.empty:
        return pd.DataFrame()
    return (
        differences.groupby("family")
        .agg(
            features=("feature", "size"),
            identical_share=("identical", "mean"),
            max_abs_difference=("max_abs_difference", "max"),
            max_relative_difference=("max_relative_difference", "max"),
        )
        .reset_index()
        .sort_values("identical_share")
    )


def sample_image_ids(
    warehouse: Path, count: int, seed: int = 0, condition: str = "A_dense"
) -> list[str]:
    """A seeded sample of fields that have features in this warehouse."""
    folder = warehouse / "features" / condition / "Image"
    names = sorted(p.stem for p in folder.glob("*.parquet"))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(names), size=min(count, len(names)), replace=False)
    return [names[i] for i in sorted(chosen)]


def morphem_differences(
    previous: DataPaths,
    current: DataPaths,
    image_ids: Sequence[str],
    conditions: Sequence[str],
) -> pd.DataFrame:
    """Compare MorphEm cell tables of the same fields in two data roots.

    One row per condition: fields present in both, whether cell counts and
    positions agree, and the largest embedding difference.
    """
    rows = []
    for condition in conditions:
        both = same_cells = 0
        largest = 0.0
        identical = True
        for image_id in image_ids:
            a_path = morphem.cells_path(previous, condition, image_id)
            b_path = morphem.cells_path(current, condition, image_id)
            if not (a_path.exists() and b_path.exists()):
                continue
            both += 1
            a = pd.read_parquet(a_path).sort_values("object_id").reset_index(drop=True)
            b = pd.read_parquet(b_path).sort_values("object_id").reset_index(drop=True)
            if len(a) != len(b) or not a["object_id"].equals(b["object_id"]):
                identical = False
                continue
            same_cells += 1
            names = [
                c for c in a.columns if c.startswith("MorphEm_") and c in b.columns
            ]
            delta = np.abs(
                a[names].to_numpy(dtype=np.float64)
                - b[names].to_numpy(dtype=np.float64)
            )
            if delta.size:
                largest = max(largest, float(np.nanmax(delta)))
                identical = identical and bool(
                    np.array_equal(
                        a[names].to_numpy(), b[names].to_numpy(), equal_nan=True
                    )
                )
        rows.append(
            {
                "condition": condition,
                "fields_in_both": both,
                "fields_with_same_cells": same_cells,
                "embeddings_identical": identical and both > 0,
                "max_abs_difference": largest,
            }
        )
    return pd.DataFrame(rows)
