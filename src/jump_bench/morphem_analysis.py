"""Analysis of the MorphEm pass: well profiles, agreement, replicate metrics, decision.

Every condition is compared with the baseline restricted to the same fields
(``A_dense_subset``), because B and C only exist for the APR subset of fields.
Profiles are medians of cell embeddings per well. Normalization and metrics reuse the
CellProfiler analysis, so numbers are comparable. All thresholds come from the
``morphem.decision`` block of the configuration, which was fixed before any result.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import KDTree

from jump_bench import analysis, evaluation, morphem, profiles, reference, workflow
from jump_bench import apr as aprmod
from jump_bench.config import Config, DataPaths, channel_names

META = "Metadata_"
MIN_PAD_DEFAULT = 0.25
MATCH_DISTANCE_PX = 8.0
ALL_CHANNELS = "all"


def write_table(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV, or remove an old one when there is nothing to write."""
    if frame.empty:
        path.unlink(missing_ok=True)
    else:
        frame.to_csv(path, index=False)


def profile_settings(config: Config) -> dict[str, float]:
    """Cell filter and matching settings (``morphem.profile`` block, with defaults)."""
    block = config["morphem"].get("profile", {})
    return {
        "max_pad_fraction": float(block.get("max_pad_fraction", MIN_PAD_DEFAULT)),
        "match_distance_px": float(block.get("match_distance_px", MATCH_DISTANCE_PX)),
    }


def condition_names(config: Config) -> dict[str, list[str]]:
    """Condition ids grouped as ``{"B": [...], "C": [...]}``."""
    settings = aprmod.configs_from(config)
    return {p: [f"{p}_{s.id}" for s in settings] for p in ("B", "C")}


def _read_cells(path: Path, columns: list[str]) -> pd.DataFrame:
    return pq.read_table(path, columns=columns).to_pandas()


def aggregate_wells(
    paths: DataPaths,
    condition: str,
    wells: list[str],
    names: list[str],
    max_pad: float,
    fields: frozenset[str] | None = None,
    workers: int = 8,
) -> pd.DataFrame:
    """Well-level profile: the median of every embedding feature over a well's cells."""
    folder = morphem.morphem_dir(paths) / "cells" / condition
    columns = ["image_id", "pad_fraction", *names]

    def one(well: str) -> pd.DataFrame | None:
        files = sorted((folder / well).glob("*.parquet"))
        if fields is not None:
            files = [f for f in files if f.stem in fields]
        frames = [_read_cells(f, columns) for f in files]
        frames = [f for f in frames if len(f)]
        if not frames:
            return None
        table = pd.concat(frames, ignore_index=True)
        kept = table[table["pad_fraction"] <= max_pad]
        if kept.empty:
            return None
        median = pd.DataFrame(
            kept[names].to_numpy(dtype=np.float64), columns=names
        ).median()
        head = pd.Series(
            {
                "Metadata_Well": well,
                "Metadata_Count_Cells": len(kept),
                "Metadata_Count_Cells_Dropped": len(table) - len(kept),
                "Metadata_Fields": len(files),
            }
        )
        return pd.concat([head, median]).to_frame().T

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [r for r in pool.map(one, wells) if r is not None]
    if not rows:
        return pd.DataFrame()
    frame = pd.concat(rows, ignore_index=True)
    frame[names] = frame[names].astype(np.float64)
    for column in (
        "Metadata_Count_Cells",
        "Metadata_Count_Cells_Dropped",
        "Metadata_Fields",
    ):
        frame[column] = frame[column].astype(int)
    return frame


def match_cells(
    centers_a: np.ndarray, centers_b: np.ndarray, max_distance: float
) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matches of cell centers by nearest neighbor within a distance.

    Returns index arrays ``(ia, ib)``. When two cells of A want the same cell of B,
    the closer one wins.
    """
    if len(centers_a) == 0 or len(centers_b) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    distance, nearest = KDTree(centers_b).query(centers_a, k=1)
    order = np.argsort(distance)
    taken: set[int] = set()
    keep_a, keep_b = [], []
    for i in order:
        if distance[i] > max_distance:
            break
        j = int(nearest[i])
        if j in taken:
            continue
        taken.add(j)
        keep_a.append(int(i))
        keep_b.append(j)
    ia = np.array(sorted(keep_a), dtype=int)
    lookup = dict(zip(keep_a, keep_b, strict=True))
    return ia, np.array([lookup[int(i)] for i in ia], dtype=int)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of matching rows."""
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denominator = np.where(na * nb == 0, np.nan, na * nb)
    return (a * b).sum(axis=1) / denominator


def cell_cosines(
    paths: DataPaths,
    condition: str,
    fields: list[str],
    channels: list[str],
    max_pad: float,
    max_distance: float,
    workers: int = 8,
) -> pd.DataFrame:
    """Cosine similarity between matched cells of the baseline and one condition.

    One row per matched cell with the cosine over all channels and per channel.
    """
    names = morphem.feature_names(channels)
    meta = ["object_id", "center_row", "center_col", "pad_fraction"]

    def one(image_id: str) -> pd.DataFrame | None:
        file_a = morphem.cells_path(paths, morphem.BASELINE, image_id)
        file_b = morphem.cells_path(paths, condition, image_id)
        if not (file_a.exists() and file_b.exists()):
            return None
        a = _read_cells(file_a, [*meta, *names])
        b = _read_cells(file_b, [*meta, *names])
        a = a[a["pad_fraction"] <= max_pad].reset_index(drop=True)
        b = b.reset_index(drop=True)
        ia, ib = match_cells(
            a[["center_row", "center_col"]].to_numpy(),
            b[["center_row", "center_col"]].to_numpy(),
            max_distance,
        )
        values_a = a[names].to_numpy(dtype=np.float64)[ia]
        values_b = b[names].to_numpy(dtype=np.float64)[ib]
        table = pd.DataFrame(
            {
                "condition": condition,
                "image_id": image_id,
                "object_id": a["object_id"].to_numpy()[ia],
                "n_cells_baseline": len(a),
                "n_cells_condition": len(b),
                "cosine_all": cosine_rows(values_a, values_b),
            }
        )
        width = morphem.EMBEDDING_DIM
        for k, name in enumerate(channels):
            part = slice(k * width, (k + 1) * width)
            table[f"cosine_{name}"] = cosine_rows(values_a[:, part], values_b[:, part])
        return table

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = [f for f in pool.map(one, fields) if f is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_cells(cosines: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    """Median and spread of matched-cell cosine, per condition and channel."""
    rows = []
    for condition, group in cosines.groupby("condition"):
        fields = group.drop_duplicates("image_id")
        baseline_cells = int(fields["n_cells_baseline"].sum())
        for channel in (ALL_CHANNELS, *channels):
            values = group[f"cosine_{channel}"].dropna().to_numpy()
            rows.append(
                {
                    "condition": condition,
                    "channel": channel,
                    "n_fields": len(fields),
                    "n_matched_cells": len(group),
                    "matched_fraction": len(group) / max(baseline_cells, 1),
                    "median_cosine": float(np.median(values))
                    if len(values)
                    else np.nan,
                    "p05_cosine": float(np.quantile(values, 0.05))
                    if len(values)
                    else np.nan,
                    "p95_cosine": float(np.quantile(values, 0.95))
                    if len(values)
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def well_agreement(
    normalized: dict[str, pd.DataFrame],
    reference_name: str,
    channels: list[str],
) -> pd.DataFrame:
    """Per-well Pearson correlation and cosine of each condition with the baseline."""
    base = normalized[reference_name].set_index("Metadata_Well")
    names = profiles.feature_columns(base.reset_index())
    width = morphem.EMBEDDING_DIM
    rows = []
    for name, frame in normalized.items():
        if name in {reference_name, morphem.BASELINE}:
            continue
        other = frame.set_index("Metadata_Well")
        common = base.index.intersection(other.index)
        a = base.loc[common, names].to_numpy(dtype=np.float64)
        b = other.loc[common, names].to_numpy(dtype=np.float64)
        pearson = _row_pearson(a, b)
        cosine = cosine_rows(a, b)
        per_channel = {
            f"pearson_{channel}": _row_pearson(
                a[:, k * width : (k + 1) * width], b[:, k * width : (k + 1) * width]
            )
            for k, channel in enumerate(channels)
        }
        table = pd.DataFrame(
            {
                "condition": name,
                "Metadata_Well": list(common),
                "pearson_all": pearson,
                "cosine_all": cosine,
                **per_channel,
            }
        )
        rows.append(table)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _row_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(axis=1) / np.where(denominator == 0, np.nan, denominator)


def decision(
    config: Config,
    metrics: pd.DataFrame,
    cell_summary: pd.DataFrame,
    wells: pd.DataFrame,
    storage: pd.DataFrame | None,
) -> pd.DataFrame:
    """Apply the preset thresholds to each APR setting and condition (B and C)."""
    limits = config["morphem"]["decision"]
    reference_row = metrics[metrics["pipeline"] == "A_dense_subset"]
    rows = []
    for setting in aprmod.configs_from(config):
        ratio = np.nan
        if storage is not None and not storage.empty:
            hit = storage[
                (storage["representation"] == setting.id)
                & (storage["channel"] == "all")
            ]["ratio_vs_lossless_dense"]
            ratio = float(hit.iloc[0]) if not hit.empty else np.nan
        for prefix in ("B", "C"):
            name = f"{prefix}_{setting.id}"
            current = metrics[metrics["pipeline"] == name]
            if current.empty or reference_row.empty:
                continue
            c, r = current.iloc[0], reference_row.iloc[0]
            cells = cell_summary[
                (cell_summary["condition"] == name)
                & (cell_summary["channel"] == ALL_CHANNELS)
            ]
            cell_cos = float(cells["median_cosine"].iloc[0]) if len(cells) else np.nan
            well_rows = wells[wells["condition"] == name]
            well_corr = (
                float(well_rows["pearson_all"].median()) if len(well_rows) else np.nan
            )
            checks = {
                "percent_replicating": bool(
                    r["percent_replicating"] - c["percent_replicating"]
                    <= limits["max_drop_percent_replicating"]
                ),
                "replicate_correlation": bool(
                    r["median_replicate_correlation"]
                    - c["median_replicate_correlation"]
                    <= limits["max_drop_median_replicate_correlation"]
                ),
                "replicate_map": bool(
                    r["replicate_map"] - c["replicate_map"]
                    <= limits["max_drop_replicate_map"]
                ),
                "well_profile": bool(
                    well_corr >= limits["min_median_well_profile_correlation"]
                ),
            }
            if prefix == "B":  # same nuclei, so cells are matched one to one
                checks["cell_cosine"] = bool(
                    cell_cos >= limits["min_median_cell_cosine"]
                )
            rows.append(
                {
                    "condition": name,
                    "apr_id": setting.id,
                    "tolerance": setting.tolerance,
                    "median_cell_cosine": cell_cos,
                    "median_well_profile_correlation": well_corr,
                    "percent_replicating": c["percent_replicating"],
                    "baseline_percent_replicating": r["percent_replicating"],
                    "median_replicate_correlation": c["median_replicate_correlation"],
                    "baseline_median_replicate_correlation": r[
                        "median_replicate_correlation"
                    ],
                    "replicate_map": c["replicate_map"],
                    "baseline_replicate_map": r["replicate_map"],
                    "storage_ratio_vs_lossless_dense": ratio,
                    **{f"pass_{k}": v for k, v in checks.items()},
                    "pass_fidelity": all(checks.values()),
                    "pass_storage": bool(
                        ratio >= limits["min_storage_ratio_vs_lossless_dense"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def umap_embedding(config: Config, normalized: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """UMAP fitted on the baseline well profiles and applied to every condition."""
    import umap

    settings = config["umap"]
    base = normalized[morphem.BASELINE]
    names = profiles.feature_columns(base)
    fit = base[names].to_numpy(dtype=np.float64)
    model = umap.UMAP(
        n_neighbors=min(int(settings["n_neighbors"]), len(fit) - 1),
        min_dist=float(settings["min_dist"]),
        random_state=int(settings["seed"]),
        n_components=2,
        metric="euclidean",
    )
    model.fit(fit)
    reference_rows = normalized["A_dense_subset"].set_index("Metadata_Well")[names]
    rows = []
    for name, frame in normalized.items():
        coords = model.transform(frame[names].to_numpy(dtype=np.float64))
        table = frame[[c for c in frame.columns if c.startswith(META)]].copy()
        table["pipeline"] = name
        table["umap1"] = coords[:, 0]
        table["umap2"] = coords[:, 1]
        values = frame.set_index("Metadata_Well")[names]
        common = values.index.intersection(reference_rows.index)
        shift = pd.Series(np.nan, index=values.index)
        shift.loc[common] = np.linalg.norm(
            values.loc[common].to_numpy() - reference_rows.loc[common].to_numpy(),
            axis=1,
        )
        table["feature_displacement_from_A"] = table["Metadata_Well"].map(shift)
        rows.append(table)
    result = pd.concat(rows, ignore_index=True)
    result["umap_seed"] = int(settings["seed"])
    result["umap_n_neighbors"] = model.n_neighbors
    result["umap_min_dist"] = float(settings["min_dist"])
    return result


def stage_summary(paths: DataPaths, n_channels: int) -> pd.DataFrame:
    """Time and throughput per condition from the per-field timing files."""
    rows = []
    for file in sorted((morphem.morphem_dir(paths) / "timing").glob("*.json")):
        record = json.loads(file.read_text(encoding="utf-8"))
        for condition, values in record["conditions"].items():
            rows.append({"condition": condition, **values})
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    out = (
        table.groupby("condition")
        .agg(
            fields=("crops", "size"),
            crops=("crops", "sum"),
            prepare_seconds=("prepare_seconds", "sum"),
            embed_seconds=("embed_seconds", "sum"),
            write_seconds=("write_seconds", "sum"),
            parquet_bytes=("bytes", "sum"),
        )
        .reset_index()
    )
    out["embed_crops_per_second"] = out["crops"] / out["embed_seconds"]
    out["embed_channel_images_per_second"] = out["embed_crops_per_second"] * n_channels
    return out


def run_environment(paths: DataPaths) -> pd.DataFrame:
    """One row per launch of the pass: model, software, device and seed."""
    rows = []
    for file in sorted(morphem.morphem_dir(paths).glob("experiment_*.json")):
        record = json.loads(file.read_text(encoding="utf-8"))
        rows.append(
            {
                "started": record.get("started"),
                "fields_to_do": record.get("fields_to_do"),
                "model_sha256": record.get("model_sha256"),
                **record.get("runtime", {}),
                **{
                    f"setting_{k}": v
                    for k, v in record.get("settings", {}).items()
                    if k != "decision"
                },
                "git_commit": (record.get("git") or {}).get("commit"),
            }
        )
    return pd.DataFrame(rows)


def run_morphem_analysis(  # noqa: C901, PLR0915
    config: Config,
    paths: DataPaths,
    results_dir: Path,
    workers: int = 8,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Build every MorphEm table the report needs, written below ``results_dir``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    settings = profile_settings(config)
    channels = channel_names(config)
    names = morphem.feature_names(channels)
    control = config["dataset"]["negative_control_jcp"]
    plate = config["dataset"]["plate"]
    wells_meta = reference.plate_wells(config, paths)
    all_wells = sorted(wells_meta["well"])
    from jump_bench import data

    table = data.load_image_table(config, paths)
    subset = workflow.apr_feature_fields(config, table, wells_meta)
    subset_wells = sorted({i.split("__")[1] for i in subset})
    conditions = condition_names(config)
    max_pad = settings["max_pad_fraction"]

    log("well profiles")
    raw: dict[str, pd.DataFrame] = {}
    raw[morphem.BASELINE] = aggregate_wells(
        paths, morphem.BASELINE, all_wells, names, max_pad, None, workers
    )
    raw["A_dense_subset"] = aggregate_wells(
        paths, morphem.BASELINE, subset_wells, names, max_pad, subset, workers
    )
    for name in conditions["B"] + conditions["C"]:
        frame = aggregate_wells(
            paths, name, subset_wells, names, max_pad, subset, workers
        )
        if not frame.empty:
            raw[name] = frame
    raw = {
        k: profiles.attach_metadata(v, wells_meta, plate)
        for k, v in raw.items()
        if not v.empty
    }
    folder = analysis.profile_dir(paths)
    for name, frame in raw.items():
        frame.to_parquet(folder / f"morphem_raw_{name}.parquet", index=False)
    clean = {k: profiles.drop_unusable(v) for k, v in raw.items()}
    shared = analysis.shared_columns(clean, list(clean))
    trimmed = {
        k: v[[c for c in v.columns if c.startswith(META) or c in set(shared)]]
        for k, v in clean.items()
    }
    normalized = profiles.normalize_to_baseline(trimmed, morphem.BASELINE, control)
    for name, frame in normalized.items():
        frame.to_parquet(folder / f"morphem_normalized_{name}.parquet", index=False)

    log("metrics")
    rows, per = [], []
    for name, frame in normalized.items():
        row, detail = analysis.evaluate_frame(
            frame,
            profiles.feature_columns(frame),
            name,
            "morphem_all",
            control,
            seed=int(config["umap"]["seed"]),
        )
        rows.append(row)
        if detail is not None:
            per.append(detail)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / "morphem_metrics.csv", index=False)
    if per:
        pd.concat(per, ignore_index=True).to_csv(
            results_dir / "morphem_replicate_per_perturbation.csv", index=False
        )

    log("matched cells")
    cosines = []
    for name in conditions["B"] + conditions["C"]:
        part = cell_cosines(
            paths,
            name,
            sorted(subset),
            channels,
            max_pad,
            settings["match_distance_px"],
            workers,
        )
        if not part.empty:
            cosines.append(part)
    all_cosines = pd.concat(cosines, ignore_index=True) if cosines else pd.DataFrame()
    cell_summary = (
        summarize_cells(all_cosines, channels) if len(all_cosines) else pd.DataFrame()
    )
    write_table(cell_summary, results_dir / "morphem_cell_agreement.csv")
    if len(all_cosines):
        all_cosines.to_parquet(results_dir / "morphem_cell_cosine.parquet", index=False)

    wells = well_agreement(normalized, "A_dense_subset", channels)
    write_table(wells, results_dir / "morphem_well_agreement.csv")
    storage_file = results_dir / "storage.csv"
    storage = pd.read_csv(storage_file) if storage_file.exists() else None
    verdict = decision(config, metrics, cell_summary, wells, storage)
    verdict.to_csv(results_dir / "morphem_decision.csv", index=False)

    log("embedding")
    embedding = umap_embedding(config, normalized)
    embedding.to_csv(results_dir / "morphem_umap_embedding.csv", index=False)

    log("comparison with CellProfiler profiles")
    comparison = compare_with_cellprofiler(paths, normalized)
    write_table(comparison, results_dir / "morphem_vs_cellprofiler.csv")
    stages = stage_summary(paths, len(channels))
    write_table(stages, results_dir / "morphem_stage_summary.csv")
    environment = run_environment(paths)
    write_table(environment, results_dir / "morphem_runs.csv")
    coverage = coverage_table(paths, table, subset, config)
    coverage.to_csv(results_dir / "morphem_coverage.csv", index=False)
    return {
        "metrics": metrics,
        "cell_summary": cell_summary,
        "wells": wells,
        "decision": verdict,
        "embedding": embedding,
        "comparison": comparison,
        "stages": stages,
        "coverage": coverage,
    }


def compare_with_cellprofiler(
    paths: DataPaths, normalized: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """How alike are well-to-well similarities in MorphEm and CellProfiler features?"""
    file = analysis.profile_dir(paths) / "selected_baseline_fit_A_dense.parquet"
    if not file.exists():
        return pd.DataFrame()
    cellprofiler = pd.read_parquet(file)
    morph = normalized[morphem.BASELINE]
    wells = sorted(set(cellprofiler["Metadata_Well"]) & set(morph["Metadata_Well"]))
    a = cellprofiler.set_index("Metadata_Well").loc[wells].reset_index()
    b = morph.set_index("Metadata_Well").loc[wells].reset_index()
    corr_a = evaluation.correlation_matrix(a, profiles.feature_columns(a))
    corr_b = evaluation.correlation_matrix(b, profiles.feature_columns(b))
    return pd.DataFrame(
        [
            {
                "comparison": "A_dense CellProfiler-style features vs MorphEm",
                "n_wells": len(wells),
                "n_cellprofiler_features": len(profiles.feature_columns(a)),
                "n_morphem_features": len(profiles.feature_columns(b)),
                "well_similarity_correlation": evaluation.similarity_matrix_agreement(
                    corr_a, corr_b
                ),
            }
        ]
    )


def coverage_table(
    paths: DataPaths,
    table: pd.DataFrame,
    subset: frozenset[str],
    config: Config,
) -> pd.DataFrame:
    """Fields, crops and failures per condition, for the feature coverage report."""
    rows = []
    failures = len(list((morphem.morphem_dir(paths) / "failures").glob("*.json")))
    for condition in [
        "A_dense",
        *chain.from_iterable(condition_names(config).values()),
    ]:
        folder = morphem.morphem_dir(paths) / "cells" / condition
        files = list(folder.glob("*/*.parquet"))
        expected = len(table) if condition == "A_dense" else len(subset)
        crops = 0
        contained = 0
        padded = 0
        for file in files:
            part = _read_cells(file, ["cell_contained", "pad_fraction"])
            crops += len(part)
            contained += int(part["cell_contained"].sum())
            padded += int(
                (
                    part["pad_fraction"] > profile_settings(config)["max_pad_fraction"]
                ).sum()
            )
        rows.append(
            {
                "condition": condition,
                "fields_expected": expected,
                "fields_done": len(files),
                "crops": crops,
                "fraction_cell_contained": contained / max(crops, 1),
                "fraction_dropped_for_padding": padded / max(crops, 1),
                "failed_fields_recorded": failures,
            }
        )
    return pd.DataFrame(rows)
