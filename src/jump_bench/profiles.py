"""Well-level profiles with PyCytominer: aggregate, normalize, select features."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pycytominer

if TYPE_CHECKING:
    from jump_bench.config import Config, DataPaths

SCOPES = ("Nuclei", "Cells", "Cytoplasm")
META = "Metadata_"
BASELINE = "A_dense"
CONTROL_QUERY = "Metadata_JCP2022 == '{jcp}'"
# A feature whose negative-control MAD is zero, or below this share of its median,
# has no usable scale. Dividing by it turns tiny differences into values near 1e15.
MIN_CONTROL_MAD_RATIO = 1e-6


def condition_ids(config: Config) -> list[str]:
    """Baseline (A), fidelity (B) and workflow (C) conditions in order."""
    apr_ids = [c["id"] for c in config["apr"]["configs"]]
    return [BASELINE, *[f"B_{a}" for a in apr_ids], *[f"C_{a}" for a in apr_ids]]


def well_population(
    features_dir: Path,
    condition_id: str,
    well: str,
    plate: str,
    exclude_border: bool = True,
    exclude_images: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Join every field of one well into a single-cell table with ``Image_`` columns.

    Compartment columns are prefixed with the compartment name, as in the
    published CellProfiler profiles. Image-level values repeat on each object
    of their field, so aggregation weights fields by object count. Objects whose
    nucleus touches the image border are left out (``exclude_border``), as in the
    published pipeline. ``exclude_images`` drops flagged fields.
    """
    scope_frames: list[pd.DataFrame] = []
    for scope in SCOPES:
        files = sorted(
            f
            for f in (features_dir / condition_id / scope).glob(
                f"{plate}__{well}__s*.parquet"
            )
            if f.stem not in exclude_images
        )
        if not files:
            continue
        frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        frame = frame.drop(columns=["condition_id"])
        if exclude_border and "touches_border" in frame:
            frame = frame[~frame["touches_border"]]
        frame = frame.drop(columns=["touches_border"], errors="ignore")
        keys = ["image_id", "object_id"]
        frame = frame.rename(
            columns={c: f"{scope}_{c}" for c in frame.columns if c not in keys}
        )
        scope_frames.append(frame.set_index(keys))
    if not scope_frames:
        return pd.DataFrame()
    population = pd.concat(scope_frames, axis=1, join="outer").reset_index()
    image_files = sorted(
        f
        for f in (features_dir / condition_id / "Image").glob(
            f"{plate}__{well}__s*.parquet"
        )
        if f.stem not in exclude_images
    )
    if image_files:
        images = pd.concat(
            [pd.read_parquet(f) for f in image_files], ignore_index=True
        ).drop(columns=["condition_id"])
        images = images.rename(
            columns={c: f"Image_{c}" for c in images.columns if c != "image_id"}
        )
        population = population.merge(images, on="image_id", how="left")
    population.insert(0, "Metadata_Well", well)
    return population


def _aggregate_well(
    args: tuple[str, str, str, str, str, frozenset[str]],
) -> pd.DataFrame:
    """Aggregate one well (worker function)."""
    features_dir, condition_id, well, plate, operation, excluded = args
    population = well_population(
        Path(features_dir), condition_id, well, plate, exclude_images=excluded
    )
    if population.empty:
        return pd.DataFrame()
    n_objects = (
        int(population["Nuclei_AreaShape_Area"].notna().sum())
        if "Nuclei_AreaShape_Area" in population
        else len(population)
    )
    feature_columns = [
        c
        for c in population.columns
        if c.split("_")[0] in {*SCOPES, "Image"} and not c.startswith(META)
    ]
    frame = population[["Metadata_Well", *feature_columns]]
    profile = pycytominer.aggregate(
        frame,
        strata=["Metadata_Well"],
        features=feature_columns,
        operation=operation,
        output_type="dataframe",
    )
    profile = profile.drop(
        columns=[c for c in profile.columns if c == "Metadata_Object_Count"],
        errors="ignore",
    )
    profile.insert(1, "Metadata_Count_Cells", n_objects)
    return profile


def aggregate_condition(
    config: Config,
    paths: DataPaths,
    condition_id: str,
    wells: list[str],
    operation: str,
    workers: int = 8,
    exclude_images: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Aggregate every well of one condition to a well-level profile."""
    features_dir = paths.warehouse / "features"
    plate = config["dataset"]["plate"]
    args = [
        (str(features_dir), condition_id, well, plate, operation, exclude_images)
        for well in wells
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        frames = [
            f for f in pool.map(_aggregate_well, args, chunksize=4) if not f.empty
        ]
    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("Metadata_Well")
        .reset_index(drop=True)
    )


def attach_metadata(
    profile: pd.DataFrame, wells_meta: pd.DataFrame, plate: str
) -> pd.DataFrame:
    """Add plate, perturbation and compound annotations to a well profile."""
    meta = wells_meta.rename(
        columns={
            "well": "Metadata_Well",
            "jcp2022": "Metadata_JCP2022",
            "pert_iname": "Metadata_pert_iname",
            "target_list": "Metadata_target_list",
            "control_type": "Metadata_control_type",
            "n_replicates": "Metadata_n_replicates",
            "row": "Metadata_Row",
            "col": "Metadata_Col",
        },
    )[
        [
            "Metadata_Well",
            "Metadata_JCP2022",
            "Metadata_pert_iname",
            "Metadata_target_list",
            "Metadata_control_type",
            "Metadata_n_replicates",
            "Metadata_Row",
            "Metadata_Col",
        ]
    ]
    merged = profile.merge(meta, on="Metadata_Well", how="left")
    merged.insert(0, "Metadata_Plate", plate)
    ordered = [c for c in merged.columns if c.startswith(META)] + [
        c for c in merged.columns if not c.startswith(META)
    ]
    return merged[ordered]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Non-metadata columns."""
    return [c for c in frame.columns if not c.startswith(META)]


def degenerate_features(
    frame: pd.DataFrame,
    control_jcp: str,
    min_ratio: float = MIN_CONTROL_MAD_RATIO,
) -> list[str]:
    """Features with no usable scale among the negative controls (sorted).

    The scale is the median absolute deviation (MAD) of the control wells. A
    feature qualifies when that MAD is zero or at most ``min_ratio`` times the
    absolute median of the controls.
    """
    controls = frame[frame["Metadata_JCP2022"] == control_jcp]
    columns = feature_columns(frame)
    values = controls[columns].to_numpy(dtype=np.float64)
    median = np.nanmedian(values, axis=0)
    mad = np.nanmedian(np.abs(values - median), axis=0)
    flagged = (mad == 0) | (mad <= min_ratio * np.abs(median))
    return sorted(c for c, bad in zip(columns, flagged, strict=True) if bad)


def normalize_to_baseline(
    profiles: dict[str, pd.DataFrame],
    baseline: str,
    control_jcp: str,
    method: str = "mad_robustize",
    min_ratio: float = MIN_CONTROL_MAD_RATIO,
) -> dict[str, pd.DataFrame]:
    """Normalize every profile with statistics fitted on the baseline controls.

    The baseline and the others are stacked, normalized once with the baseline
    negative-control wells as the reference ``samples``, then split again. This
    keeps one transformation, so shifts introduced by APR remain visible.
    Features without a usable control scale (see ``degenerate_features``) are
    left out of every profile.
    """
    stacked = []
    for name, frame in profiles.items():
        tagged = frame.copy()
        tagged.insert(0, "Metadata_Pipeline", name)
        stacked.append(tagged)
    merged = pd.concat(stacked, ignore_index=True, sort=False)
    reference = merged[merged["Metadata_Pipeline"] == baseline]
    merged = merged.drop(columns=degenerate_features(reference, control_jcp, min_ratio))
    samples = (
        f"Metadata_Pipeline == '{baseline}' and Metadata_JCP2022 == '{control_jcp}'"
    )
    normalized = pycytominer.normalize(
        merged,
        features=feature_columns(merged.drop(columns=["Metadata_Pipeline"])),
        meta_features=[c for c in merged.columns if c.startswith(META)],
        samples=samples,
        method=method,
        output_type="dataframe",
    )
    return {
        name: normalized[  # ty: ignore[unresolved-attribute]
            normalized["Metadata_Pipeline"] == name  # ty: ignore[invalid-argument-type]
        ]
        .drop(columns=["Metadata_Pipeline"])
        .reset_index(drop=True)
        for name in profiles
    }


def normalize_own(
    frame: pd.DataFrame,
    control_jcp: str,
    method: str = "mad_robustize",
    min_ratio: float = MIN_CONTROL_MAD_RATIO,
) -> pd.DataFrame:
    """Normalize one profile with its own negative-control wells.

    Features without a usable control scale are dropped first.
    """
    frame = frame.drop(columns=degenerate_features(frame, control_jcp, min_ratio))
    return pycytominer.normalize(  # ty: ignore[invalid-return-type]
        frame,
        features=feature_columns(frame),
        meta_features=[c for c in frame.columns if c.startswith(META)],
        samples=CONTROL_QUERY.format(jcp=control_jcp),
        method=method,
        output_type="dataframe",
    )


def select_features(frame: pd.DataFrame, operations: list[str]) -> pd.DataFrame:
    """PyCytominer feature selection (variance, NaN, correlation, blocklist)."""
    return pycytominer.feature_select(  # ty: ignore[invalid-return-type]
        frame,
        features=feature_columns(frame),
        operation=operations,
        output_type="dataframe",
    )


def drop_unusable(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop columns with any non-finite value (kept out of shared analyses)."""
    columns = feature_columns(frame)
    values = frame[columns].to_numpy(dtype=np.float64)
    keep = [
        c for c, ok in zip(columns, np.isfinite(values).all(axis=0), strict=True) if ok
    ]
    return frame[[c for c in frame.columns if c.startswith(META)] + keep]
