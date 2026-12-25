"""Profile building, comparison with published profiles, and embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from jump_bench import evaluation, profiles, reference
from jump_bench.config import Config, DataPaths

META = "Metadata_"
PUBLISHED = "D_published"
SELECTION_OPERATIONS = [
    "variance_threshold",
    "drop_na_columns",
    "correlation_threshold",
    "blocklist",
]
OPERATIONS = ("mean", "median")
HIGH_PEARSON = 0.9  # a feature "agrees" when its well-level Pearson exceeds this


def profile_dir(paths: DataPaths) -> Path:
    """Directory of well-level profile tables."""
    folder = paths.warehouse / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_published(
    config: Config, paths: DataPaths, wells_meta: pd.DataFrame
) -> pd.DataFrame:
    """Published CellProfiler well profile in the same layout as ours."""
    frame = reference.published_profiles(config, paths)
    frame = frame.rename(columns={"Metadata_Well": "Metadata_Well"})
    feature_columns = [c for c in frame.columns if not c.startswith(META)]
    frame = frame[["Metadata_Well", *feature_columns]]
    count_source = reference.published_image_counts(config, paths)[
        ["Metadata_Well", "Metadata_Count_Cells"]
    ]
    frame = frame.merge(count_source, on="Metadata_Well", how="left")
    ordered = ["Metadata_Well", "Metadata_Count_Cells", *feature_columns]
    return profiles.attach_metadata(
        frame[ordered], wells_meta, config["dataset"]["plate"]
    )


def build_raw_profiles(
    config: Config,
    paths: DataPaths,
    wells_meta: pd.DataFrame,
    workers: int,
    image_ids: list[str],
    apr_fields: frozenset[str],
    flagged: frozenset[str] = frozenset(),
) -> dict[str, dict[str, pd.DataFrame]]:
    """Aggregate every condition with each operation and save them.

    Besides the conditions, two views of the baseline are built:
    ``A_dense_subset`` (only the fields that also have APR conditions, for matched
    comparisons) and ``A_dense_unflagged`` (flagged fields left out, to show what
    exclusions change). The published profile is stored under ``mean`` only.

    Returns:
        ``{operation: {condition: profile}}``.
    """
    plate = config["dataset"]["plate"]
    wells = sorted(wells_meta["well"])
    not_subset = frozenset(i for i in image_ids if i not in apr_fields)
    views: dict[str, tuple[str, frozenset[str]]] = {
        c: (c, frozenset()) for c in profiles.condition_ids(config)
    }
    views["A_dense_subset"] = (profiles.BASELINE, not_subset)
    views["A_dense_unflagged"] = (profiles.BASELINE, flagged)
    out: dict[str, dict[str, pd.DataFrame]] = {}
    folder = profile_dir(paths)
    for operation in OPERATIONS:
        out[operation] = {}
        for name, (condition, excluded) in views.items():
            frame = profiles.aggregate_condition(
                config,
                paths,
                condition,
                wells,
                operation,
                workers=workers,
                exclude_images=excluded,
            )
            if frame.empty:
                continue
            frame = profiles.attach_metadata(frame, wells_meta, plate)
            frame.to_parquet(folder / f"raw_{name}_{operation}.parquet", index=False)
            out[operation][name] = frame
    published = load_published(config, paths, wells_meta)
    published.to_parquet(folder / f"raw_{PUBLISHED}_mean.parquet", index=False)
    out["mean"][PUBLISHED] = published
    return out


def shared_columns(frames: dict[str, pd.DataFrame], names: list[str]) -> list[str]:
    """Feature columns present in every named profile."""
    sets = [set(profiles.feature_columns(frames[n])) for n in names]
    common = set.intersection(*sets) if sets else set()
    first = profiles.feature_columns(frames[names[0]])
    return [c for c in first if c in common]


def choose_operation(
    raw: dict[str, dict[str, pd.DataFrame]], baseline: str = profiles.BASELINE
) -> tuple[str, pd.DataFrame]:
    """Pick the aggregation (mean or median) that best matches the published profile.

    The published profiles are mean-aggregated. This compares the baseline's
    mean and median profiles with them on shared features and reports the
    median feature correlation for each.
    """
    published = raw["mean"][PUBLISHED]
    rows = []
    for operation in OPERATIONS:
        ours = raw[operation][baseline]
        columns = shared_columns({"a": ours, "d": published}, ["a", "d"])
        agreement = evaluation.feature_agreement(ours, published, columns)
        rows.append(
            {
                "operation": operation,
                "n_shared_features": len(columns),
                "median_pearson": float(agreement["pearson"].median()),
                "median_spearman": float(agreement["spearman"].median()),
            }
        )
    table = pd.DataFrame(rows)
    best = str(
        table.sort_values("median_pearson", ascending=False)["operation"].iloc[0]
    )
    return best, table


def process_profiles(
    config: Config,
    raw: dict[str, pd.DataFrame],
    paths: DataPaths,
) -> dict[str, Any]:
    """Normalize, select features and save every processed profile.

    Baseline-fitted: conditions A, B and C use one transformation fitted on the
    baseline's negative controls, and one feature set selected on the baseline.
    Own-fitted: each pipeline, including the published one, is normalized and
    selected on its own controls for the full-feature-set comparison.
    """
    control = config["dataset"]["negative_control_jcp"]
    folder = profile_dir(paths)
    ours = {k: v for k, v in raw.items() if k != PUBLISHED}
    own_columns = {name: profiles.drop_unusable(frame) for name, frame in ours.items()}
    common = shared_columns(own_columns, list(own_columns))
    trimmed = {
        name: frame[
            [c for c in frame.columns if c.startswith(META) or c in set(common)]
        ]
        for name, frame in own_columns.items()
    }
    fitted = profiles.normalize_to_baseline(trimmed, profiles.BASELINE, control)
    selected_base = profiles.select_features(
        fitted[profiles.BASELINE], list(SELECTION_OPERATIONS)
    )
    selected_columns = profiles.feature_columns(selected_base)
    result: dict[str, Any] = {
        "degenerate_features": profiles.degenerate_features(
            trimmed[profiles.BASELINE], control
        ),
        "selected_columns": selected_columns,
        "baseline_fitted": {},
        "own_fitted": {},
        "own_selected": {},
    }
    for name, frame in fitted.items():
        frame.to_parquet(
            folder / f"normalized_baseline_fit_{name}.parquet", index=False
        )
        keep = [c for c in frame.columns if c.startswith(META)] + selected_columns
        subset = frame[keep]
        subset.to_parquet(folder / f"selected_baseline_fit_{name}.parquet", index=False)
        result["baseline_fitted"][name] = subset
    published_clean = profiles.drop_unusable(raw[PUBLISHED])
    own: dict[str, pd.DataFrame] = {
        name: profiles.normalize_own(frame, control)
        for name, frame in {**own_columns, PUBLISHED: published_clean}.items()
    }
    for name, frame in own.items():
        frame.to_parquet(folder / f"normalized_own_fit_{name}.parquet", index=False)
        selected = profiles.select_features(frame, list(SELECTION_OPERATIONS))
        selected.to_parquet(folder / f"selected_own_fit_{name}.parquet", index=False)
        result["own_fitted"][name] = frame
        result["own_selected"][name] = selected
    shared_with_published = [
        c
        for c in selected_columns
        if c in set(profiles.feature_columns(own[PUBLISHED]))
    ]
    result["shared_with_published"] = shared_with_published
    result["published_shared"] = own[PUBLISHED][
        [c for c in own[PUBLISHED].columns if c.startswith(META)]
        + shared_with_published
    ]
    result["published_shared"].to_parquet(
        folder / "shared_published_own_fit.parquet", index=False
    )
    return result


def evaluate_frame(
    frame: pd.DataFrame,
    columns: list[str],
    pipeline_name: str,
    feature_set: str,
    control: str,
    seed: int = 0,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Replicate, retrieval and control metrics of one well-level profile table.

    Returns the metrics row and the per-perturbation table (None without replicates).
    """
    mask = (frame["Metadata_JCP2022"] == control).to_numpy()
    replicate = evaluation.replicate_consistency(
        frame, columns, seed=seed, exclude={control}
    )
    positives = evaluation.same_label_matrix(frame["Metadata_JCP2022"].to_numpy())
    positives &= ~(mask[:, None] | mask[None, :])
    ap, ap_p, ap_each = (np.nan, np.nan, np.array([]))
    if positives.any():
        ap, ap_p, ap_each = evaluation.mean_average_precision(
            frame, columns, positives, seed=seed, n_permutations=500
        )
    targets = evaluation.shared_target_matrix(frame["Metadata_target_list"])
    target_ap, target_p, _ = (
        evaluation.mean_average_precision(
            frame, columns, targets, seed=seed, n_permutations=200
        )
        if targets.any()
        else (np.nan, np.nan, np.array([]))
    )
    separation = evaluation.control_separation(frame, columns, mask)
    spatial = evaluation.spatial_effects(frame, columns)
    interval = (
        evaluation.bootstrap_interval(
            replicate.per_perturbation["median_correlation"].to_numpy()
        )
        if replicate.n_perturbations
        else (np.nan, np.nan)
    )
    ap_interval = (
        evaluation.bootstrap_interval(ap_each[np.isfinite(ap_each)], statistic="mean")
        if np.isfinite(ap_each).any()
        else (np.nan, np.nan)
    )
    row = {
        "pipeline": pipeline_name,
        "feature_set": feature_set,
        "n_features": len(columns),
        "n_wells": len(frame),
        "n_replicated_perturbations": replicate.n_perturbations,
        "median_replicate_correlation": replicate.median_replicate_correlation,
        "median_replicate_correlation_ci_low": interval[0],
        "median_replicate_correlation_ci_high": interval[1],
        "null_threshold": replicate.null_threshold,
        "percent_replicating": replicate.percent_replicating,
        "replicate_map": ap,
        "replicate_map_p": ap_p,
        "replicate_map_ci_low": ap_interval[0],
        "replicate_map_ci_high": ap_interval[1],
        "target_map": target_ap,
        "target_map_p": target_p,
        **separation,
        **spatial,
    }
    table = None
    if replicate.n_perturbations:
        table = replicate.per_perturbation.copy()
        table["mean_ap"] = table["perturbation"].map(
            pd.Series(ap_each, index=frame["Metadata_JCP2022"].to_numpy())
            .groupby(level=0)
            .mean()
        )
        table.insert(0, "feature_set", feature_set)
        table.insert(0, "pipeline", pipeline_name)
    return row, table


def evaluate_profiles(
    config: Config,
    processed: dict[str, Any],
    raw: dict[str, pd.DataFrame],
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Metrics for every pipeline and feature set.

    Feature sets: ``shared`` (baseline-selected features also in the published
    profile), ``baseline_selected`` (baseline-selected features), ``own_full``
    (each pipeline's own selected features).
    """
    control = config["dataset"]["negative_control_jcp"]
    rows: list[dict[str, Any]] = []
    per_perturbation: list[pd.DataFrame] = []

    def run(
        frame: pd.DataFrame, columns: list[str], pipeline_name: str, feature_set: str
    ) -> None:
        row, table = evaluate_frame(
            frame, columns, pipeline_name, feature_set, control, seed
        )
        rows.append(row)
        if table is not None:
            per_perturbation.append(table)

    shared = processed["shared_with_published"]
    for name, frame in processed["baseline_fitted"].items():
        columns = profiles.feature_columns(frame)
        run(frame, columns, name, "baseline_selected")
        run(frame, [c for c in columns if c in set(shared)], name, "shared")
    published_frame = processed["published_shared"]
    run(published_frame, shared, PUBLISHED, "shared")
    for name, frame in processed["own_selected"].items():
        run(frame, profiles.feature_columns(frame), name, "own_full")
    return {
        "metrics": pd.DataFrame(rows),
        "per_perturbation": pd.concat(per_perturbation, ignore_index=True)
        if per_perturbation
        else pd.DataFrame(),
    }


def reference_for(name: str) -> str:
    """Profile a pipeline is compared with: matched fields for APR, else baseline."""
    if name.startswith(("B_", "C_")):
        return "A_dense_subset"
    return profiles.BASELINE


def agreement_tables(
    config: Config, raw: dict[str, pd.DataFrame], processed: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Feature-level and profile-level agreement of each pipeline with its reference.

    APR conditions (B, C) are compared with the baseline restricted to the same
    fields; the published profile is compared with the full baseline on the
    features they share.
    """
    feature_rows: list[pd.DataFrame] = []
    summaries: list[pd.DataFrame] = []
    matrix_rows: list[dict[str, Any]] = []
    shared = processed["shared_with_published"]
    for name, frame in raw.items():
        if name in {profiles.BASELINE, "A_dense_subset"}:
            continue
        reference_name = (
            reference_for(name) if name != "A_dense_unflagged" else profiles.BASELINE
        )
        baseline = raw[reference_name]
        columns = [
            c
            for c in profiles.feature_columns(baseline)
            if c in set(profiles.feature_columns(frame))
        ]
        wells_in_common = sorted(
            set(baseline["Metadata_Well"]) & set(frame["Metadata_Well"])
        )
        left = baseline[baseline["Metadata_Well"].isin(wells_in_common)]
        right = frame[frame["Metadata_Well"].isin(wells_in_common)]
        agreement = evaluation.feature_agreement(left, right, columns)
        label = f"{reference_name} vs {name}"
        agreement.insert(0, "comparison", label)
        feature_rows.append(agreement)
        for group in ("family", "channel", "compartment"):
            summary = evaluation.summarize_agreement(agreement, [group])
            summary.insert(0, "comparison", label)
            summary.insert(1, "group", group)
            summaries.append(summary.rename(columns={group: "value"}))
        base_norm = processed["baseline_fitted"].get(reference_name)
        if name == PUBLISHED:
            ref_matrix = evaluation.correlation_matrix(
                processed["baseline_fitted"][profiles.BASELINE], shared
            )
            other_matrix = evaluation.correlation_matrix(
                processed["published_shared"], shared
            )
        elif base_norm is not None and name in processed["baseline_fitted"]:
            other = processed["baseline_fitted"][name]
            common = [
                w
                for w in base_norm["Metadata_Well"]
                if w in set(other["Metadata_Well"])
            ]
            ref_rows = base_norm.set_index("Metadata_Well").loc[common].reset_index()
            other_rows = other.set_index("Metadata_Well").loc[common].reset_index()
            cols = profiles.feature_columns(other_rows)
            ref_matrix = evaluation.correlation_matrix(ref_rows, cols)
            other_matrix = evaluation.correlation_matrix(other_rows, cols)
        else:
            continue
        matrix_rows.append(
            {
                "pipeline": name,
                "reference": reference_name,
                "wells": len(ref_matrix),
                "similarity_matrix_correlation_with_reference": (
                    evaluation.similarity_matrix_agreement(ref_matrix, other_matrix)
                ),
            }
        )
    return {
        "feature_agreement": pd.concat(feature_rows, ignore_index=True),
        "agreement_summary": pd.concat(summaries, ignore_index=True),
        "similarity_agreement": pd.DataFrame(matrix_rows),
    }


def feature_coverage(ours: pd.DataFrame, published: pd.DataFrame) -> pd.DataFrame:
    """Compare feature inventories by compartment and family."""
    ours_columns = set(profiles.feature_columns(ours))
    published_columns = set(profiles.feature_columns(published))
    rows = []
    for column in sorted(ours_columns | published_columns):
        compartment, family, channel = evaluation.parse_feature(column)
        rows.append(
            {
                "feature": column,
                "compartment": compartment,
                "family": family,
                "channel": channel,
                "in_cp_anywhere": column in ours_columns,
                "in_published": column in published_columns,
            },
        )
    frame = pd.DataFrame(rows)
    frame["status"] = np.select(
        [
            frame["in_cp_anywhere"] & frame["in_published"],
            frame["in_published"],
            frame["in_cp_anywhere"],
        ],
        ["both", "published_only", "cp_anywhere_only"],
        default="neither",
    )
    return frame


def write_json(path: Path, payload: object) -> None:
    """Write indented JSON, converting NumPy values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            default=lambda o: o.item() if isinstance(o, np.generic) else str(o),
        )
    )


def umap_embeddings(config: Config, processed: dict[str, Any]) -> pd.DataFrame:
    """Embed every pipeline in one UMAP space fitted on the baseline.

    The model is fitted on the baseline (A) profiles over the shared feature
    set and then applied to B, C and the published profiles, so coordinates are
    comparable. The published profiles use their own normalization.
    Also adds per-well displacement from A in the normalized feature space.
    """
    import umap

    settings = config["umap"]
    shared = processed["shared_with_published"]
    baseline = processed["baseline_fitted"][profiles.BASELINE]
    frames = {**processed["baseline_fitted"], PUBLISHED: processed["published_shared"]}
    fit = baseline[shared].to_numpy(dtype=np.float64)
    model = umap.UMAP(
        n_neighbors=min(int(settings["n_neighbors"]), len(fit) - 1),
        min_dist=float(settings["min_dist"]),
        random_state=int(settings["seed"]),
        n_components=2,
        metric="euclidean",
    )
    model.fit(fit)
    rows = []
    base_index = baseline.set_index("Metadata_Well")[shared]
    for name, frame in frames.items():
        coords = model.transform(frame[shared].to_numpy(dtype=np.float64))
        table = frame[[c for c in frame.columns if c.startswith(META)]].copy()
        table["pipeline"] = name
        table["umap1"] = coords[:, 0]
        table["umap2"] = coords[:, 1]
        values = frame.set_index("Metadata_Well")[shared]
        common = values.index.intersection(base_index.index)
        displacement = pd.Series(np.nan, index=values.index)
        displacement.loc[common] = np.linalg.norm(
            values.loc[common].to_numpy() - base_index.loc[common].to_numpy(), axis=1
        )
        table["feature_displacement_from_A"] = table["Metadata_Well"].map(displacement)
        rows.append(table)
    result = pd.concat(rows, ignore_index=True)
    result["umap_seed"] = int(settings["seed"])
    result["umap_n_neighbors"] = model.n_neighbors
    result["umap_min_dist"] = float(settings["min_dist"])
    return result


def exploratory_embeddings(
    config: Config, processed: dict[str, Any], fidelity: pd.DataFrame
) -> pd.DataFrame:
    """Separate UMAPs: the baseline's selected features, and APR statistics per well."""
    import umap

    settings = config["umap"]
    rows = []
    selected = processed["own_selected"][profiles.BASELINE]
    columns = profiles.feature_columns(selected)
    model = umap.UMAP(
        n_neighbors=int(settings["n_neighbors"]),
        min_dist=float(settings["min_dist"]),
        random_state=int(settings["seed"]),
    )
    coords = model.fit_transform(selected[columns].to_numpy(dtype=np.float64))
    table = selected[[c for c in selected.columns if c.startswith(META)]].copy()
    table["embedding"] = "A_full_selected_features"
    table["umap1"], table["umap2"] = coords[:, 0], coords[:, 1]
    rows.append(table)
    well = fidelity["image_id"].str.split("__").str[1].rename("Metadata_Well")
    stats = fidelity.assign(Metadata_Well=well)
    stats["bytes_ratio"] = stats["apr_bytes"] / stats["raw_bytes"]
    wide = stats.pivot_table(
        index="Metadata_Well",
        columns=["apr_id", "channel"],
        values=["ssim", "rmse", "bytes_ratio"],
        aggfunc="mean",
    )
    wide.columns = ["_".join(map(str, c)) for c in wide.columns]
    wide = wide.dropna(axis=1, how="any")
    if len(wide) > int(settings["n_neighbors"]):
        values = (wide - wide.mean()) / wide.std(ddof=0).replace(0, 1)
        coords = umap.UMAP(
            n_neighbors=int(settings["n_neighbors"]),
            min_dist=float(settings["min_dist"]),
            random_state=int(settings["seed"]),
        ).fit_transform(values.to_numpy())
        apr_table = pd.DataFrame(
            {
                "Metadata_Well": wide.index,
                "embedding": "apr_statistics",
                "umap1": coords[:, 0],
                "umap2": coords[:, 1],
            }
        )
        meta = processed["baseline_fitted"][profiles.BASELINE][
            [
                c
                for c in processed["baseline_fitted"][profiles.BASELINE].columns
                if c.startswith(META)
            ]
        ]
        rows.append(apr_table.merge(meta, on="Metadata_Well", how="left"))
    return pd.concat(rows, ignore_index=True)


def consolidate(
    config: Config, paths: DataPaths, run_ids: list[str]
) -> dict[str, pd.DataFrame]:
    """Merge the field records of the given runs into warehouse tables and the database.

    Raises:
        ValueError: If a field appears in more than one of the runs.
    """
    from jump_bench import segmentation as seg_module
    from jump_bench import warehouse

    merged: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for run_id in run_ids:
        run_dir = paths.warehouse / "runs" / run_id
        records = warehouse.read_done_records(run_dir)
        fields = {row["image_id"] for row in records.get("field_status", [])}
        if fields & seen:
            raise ValueError(
                f"fields repeated across runs: {sorted(fields & seen)[:3]}"
            )
        seen |= fields
        for name, rows in records.items():
            merged.setdefault(name, []).extend(rows)
    experiments = []
    for run_id in run_ids:
        path = paths.warehouse / "runs" / run_id / "experiment.json"
        if path.exists():
            experiments.append(json.loads(path.read_text()))
    extra = {"images": warehouse.images_table(config, paths)}
    if experiments:
        extra["experiments"] = pd.DataFrame(experiments)
    runs_path = paths.warehouse / "segmentation" / "segmentation_runs.parquet"
    if runs_path.exists():
        extra["segmentation_runs"] = pd.read_parquet(runs_path)
    warehouse.write_tables(paths.warehouse, merged, extra)
    _ = seg_module
    tables = {
        path.stem: pd.read_parquet(path)
        for path in (paths.warehouse / warehouse.TABLE_DIR).glob("*.parquet")
    }
    return tables


def apr_decision(
    config: Config,
    metrics: pd.DataFrame,
    feature_agreement: pd.DataFrame,
    storage: pd.DataFrame,
) -> pd.DataFrame:
    """Apply the preset thresholds to each APR setting.

    Replicate metrics compare each condition with the baseline restricted to the
    same fields (``A_dense_subset``). For condition B the masks are the baseline's,
    so morphology (AreaShape) is identical by construction and is left out of the
    feature-agreement test.
    """
    limits = config["decision"]
    rows = []
    reference = metrics[
        (metrics["pipeline"] == "A_dense_subset")
        & (metrics["feature_set"] == "baseline_selected")
    ]
    for apr_cfg in config["apr"]["configs"]:
        for prefix in ("B", "C"):
            name = f"{prefix}_{apr_cfg['id']}"
            current = metrics[
                (metrics["pipeline"] == name)
                & (metrics["feature_set"] == "baseline_selected")
            ]
            if current.empty or reference.empty:
                continue
            c, r = current.iloc[0], reference.iloc[0]
            agreement = feature_agreement[
                feature_agreement["comparison"] == f"A_dense_subset vs {name}"
            ]
            if prefix == "B":
                agreement = agreement[agreement["family"] != "Morphology (AreaShape)"]
            pearson = (
                float(agreement["pearson"].median()) if not agreement.empty else np.nan
            )
            fraction = (
                float((agreement["pearson"].dropna() > HIGH_PEARSON).mean())
                if agreement["pearson"].notna().any()
                else np.nan
            )
            ratio = storage[
                (storage["representation"] == apr_cfg["id"])
                & (storage["channel"] == "all")
            ]["ratio_vs_lossless_dense"]
            ratio_value = float(ratio.iloc[0]) if not ratio.empty else np.nan
            checks = {
                "feature_agreement": bool(
                    pearson >= limits["min_median_feature_pearson"]
                    and fraction >= limits["min_fraction_features_pearson_0_9"]
                ),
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
            }
            rows.append(
                {
                    "condition": name,
                    "apr_id": apr_cfg["id"],
                    "tolerance": apr_cfg["tolerance"],
                    "median_feature_pearson": pearson,
                    "fraction_features_pearson_above_0_9": fraction,
                    "percent_replicating": c["percent_replicating"],
                    "baseline_percent_replicating": r["percent_replicating"],
                    "median_replicate_correlation": c["median_replicate_correlation"],
                    "baseline_median_replicate_correlation": r[
                        "median_replicate_correlation"
                    ],
                    "replicate_map": c["replicate_map"],
                    "baseline_replicate_map": r["replicate_map"],
                    "storage_ratio_vs_lossless_dense": ratio_value,
                    **{f"pass_{k}": v for k, v in checks.items()},
                    "pass_fidelity": all(checks.values()),
                    "pass_storage": bool(
                        ratio_value >= limits["min_storage_ratio_vs_lossless_dense"]
                    ),
                },
            )
    return pd.DataFrame(rows)


def well_summary(
    wells_meta: pd.DataFrame,
    raw: dict[str, pd.DataFrame],
    quality: pd.DataFrame,
    fidelity: pd.DataFrame,
    flags: pd.DataFrame,
    embedding: pd.DataFrame,
) -> pd.DataFrame:
    """One row per well: annotation, cell counts, quality, APR statistics and flags."""
    summary = wells_meta.rename(columns={"well": "Metadata_Well"}).copy()
    baseline = raw[profiles.BASELINE][["Metadata_Well", "Metadata_Count_Cells"]].rename(
        columns={"Metadata_Count_Cells": "cells_cp_anywhere"}
    )
    published = raw[PUBLISHED][["Metadata_Well", "Metadata_Count_Cells"]].rename(
        columns={"Metadata_Count_Cells": "cells_published"}
    )
    summary = summary.merge(baseline, on="Metadata_Well", how="left").merge(
        published, on="Metadata_Well", how="left"
    )
    dense = quality[
        (quality["representation_id"] == "dense")
        & quality["metric"].isin(
            [
                "ImageQuality_PowerLogLogSlope",
                "ImageQuality_FocusScore",
                "DoG_BrightBlobCount",
            ]
        )
    ]
    dense = dense.assign(
        Metadata_Well=dense["image_id"].str.split("__").str[1],
        name=dense["metric"] + "__" + dense["channel"].replace("", "all"),
    )
    wide = dense.pivot_table(
        index="Metadata_Well", columns="name", values="value", aggfunc="mean"
    )
    summary = summary.merge(wide.reset_index(), on="Metadata_Well", how="left")
    if not flags.empty:
        counts = (
            flags.assign(  # ty: ignore[no-matching-overload]
                Metadata_Well=flags["image_id"].str.split("__").str[1]
            )
            .groupby("Metadata_Well")
            .size()
            .rename("flagged_fields")
        )
        summary = summary.merge(counts.reset_index(), on="Metadata_Well", how="left")
    summary["flagged_fields"] = (
        summary.get("flagged_fields", pd.Series(0, index=summary.index))
        .fillna(0)
        .astype(int)
    )
    stats = fidelity.assign(Metadata_Well=fidelity["image_id"].str.split("__").str[1])
    stats = stats.assign(bytes_ratio=stats["apr_bytes"] / stats["raw_bytes"])
    wide_apr = stats.pivot_table(
        index="Metadata_Well",
        columns="apr_id",
        values=["bytes_ratio", "ssim"],
        aggfunc="mean",
    )
    wide_apr.columns = [f"{a}__{b}" for a, b in wide_apr.columns]
    summary = summary.merge(wide_apr.reset_index(), on="Metadata_Well", how="left")
    displacement = embedding.pivot_table(
        index="Metadata_Well",
        columns="pipeline",
        values="feature_displacement_from_A",
        aggfunc="first",
    )
    displacement.columns = [f"displacement__{c}" for c in displacement.columns]
    return summary.merge(displacement.reset_index(), on="Metadata_Well", how="left")


def run_analysis(  # noqa: PLR0915
    config: Config,
    paths: DataPaths,
    run_ids: list[str],
    results_dir: Path,
    workers: int = 8,
    log: Any = print,  # noqa: ANN401
) -> dict[str, Any]:
    """Build every table, profile, metric and embedding the report needs.

    Writes CSV tables and JSON summaries below ``results_dir`` and returns the
    in-memory results (for the report builder).
    """
    from jump_bench import data, summaries, warehouse, workflow

    results_dir.mkdir(parents=True, exist_ok=True)
    log("consolidating field records")
    tables = consolidate(config, paths, run_ids)
    counts = warehouse.build_database(
        paths.warehouse, paths.warehouse / warehouse.DATABASE
    )
    out: dict[str, Any] = {"table_counts": counts}
    wells_meta = reference.plate_wells(config, paths)
    table = data.load_image_table(config, paths)
    apr_fields = workflow.apr_feature_fields(config, table, wells_meta)

    log("summaries")
    status = tables["field_status"]
    out["field_status"] = status["status"].value_counts().to_dict()
    storage = summaries.storage_summary(
        tables["storage_baselines"], tables["apr_fidelity"], tables["image_artifacts"]
    )
    fidelity = summaries.fidelity_summary(tables["apr_fidelity"])
    density = summaries.storage_by_density(
        tables["storage_baselines"],
        tables["apr_fidelity"],
        tables["segmentation_field"],
        "seg_dense",
    )
    levels = (
        summaries.particle_level_summary(tables["apr_levels"], tables["apr_fidelity"])
        if "apr_levels" in tables
        else pd.DataFrame()
    )
    flags = summaries.quality_flags(
        tables["image_quality"], tables["segmentation_field"]
    )
    shift = summaries.quality_shift(tables["image_quality"])
    seg_summary = summaries.segmentation_summary(tables["segmentation_field"])
    seg_agreement = summaries.segmentation_agreement(tables["objects"])
    stages = summaries.stage_summary(tables["benchmarks"])
    for name, frame in {
        "storage": storage,
        "storage_by_density": density,
        "apr_collapsed_images": summaries.collapsed_images(tables["apr_fidelity"]),
        "apr_fidelity_summary": fidelity,
        "apr_particle_levels": levels,
        "quality_flags": flags,
        "quality_shift": shift,
        "segmentation_summary": seg_summary,
        "segmentation_agreement": seg_agreement,
        "stage_summary": stages,
    }.items():
        frame.to_csv(results_dir / f"{name}.csv", index=False)
        out[name] = frame

    log("profiles")
    flagged = frozenset(flags["image_id"]) if not flags.empty else frozenset()
    raw_by_op = build_raw_profiles(
        config, paths, wells_meta, workers, list(table["image_id"]), apr_fields, flagged
    )
    operation, operation_table = choose_operation(raw_by_op)
    operation_table.to_csv(results_dir / "aggregation_choice.csv", index=False)
    out["aggregation_operation"] = operation
    raw = {
        **raw_by_op[operation],
        PUBLISHED: raw_by_op["mean"][PUBLISHED],
    }
    processed = process_profiles(config, raw, paths)
    pd.DataFrame({"feature": processed["degenerate_features"]}).to_csv(
        results_dir / "degenerate_features.csv", index=False
    )
    log("evaluation")
    evaluated = evaluate_profiles(
        config, processed, raw, seed=int(config["umap"]["seed"])
    )
    evaluated["metrics"].to_csv(results_dir / "profile_metrics.csv", index=False)
    evaluation.paired_drops(
        evaluated["per_perturbation"],
        reference="A_dense_subset",
        feature_set="baseline_selected",
        seed=int(config["umap"]["seed"]),
    ).to_csv(results_dir / "apr_paired_drops.csv", index=False)
    evaluated["per_perturbation"].to_csv(
        results_dir / "replicate_per_perturbation.csv", index=False
    )
    agreement = agreement_tables(config, raw, processed)
    agreement["agreement_summary"].to_csv(
        results_dir / "agreement_summary.csv", index=False
    )
    agreement["similarity_agreement"].to_csv(
        results_dir / "similarity_agreement.csv", index=False
    )
    agreement["feature_agreement"].to_parquet(
        results_dir / "feature_agreement.parquet", index=False
    )
    coverage = feature_coverage(raw[profiles.BASELINE], raw[PUBLISHED])
    coverage.to_csv(results_dir / "feature_coverage.csv", index=False)
    decision = apr_decision(
        config, evaluated["metrics"], agreement["feature_agreement"], storage
    )
    decision.to_csv(results_dir / "apr_decision.csv", index=False)
    log("embeddings")
    embedding = umap_embeddings(config, processed)
    embedding.to_csv(results_dir / "umap_embedding.csv", index=False)
    exploratory = exploratory_embeddings(config, processed, tables["apr_fidelity"])
    exploratory.to_csv(results_dir / "umap_exploratory.csv", index=False)
    wells_table = well_summary(
        wells_meta,
        raw,
        tables["image_quality"],
        tables["apr_fidelity"],
        flags,
        embedding,
    )
    wells_table.to_csv(results_dir / "well_summary.csv", index=False)
    summaries.count_agreement(wells_table).to_csv(
        results_dir / "count_agreement.csv", index=False
    )
    out.update(
        {
            "metrics": evaluated["metrics"],
            "per_perturbation": evaluated["per_perturbation"],
            "agreement": agreement,
            "coverage": coverage,
            "decision": decision,
            "embedding": embedding,
            "exploratory": exploratory,
            "wells_meta": wells_meta,
            "raw": raw,
            "processed_columns": {
                "selected": len(processed["selected_columns"]),
                "shared_with_published": len(processed["shared_with_published"]),
            },
        },
    )
    out["table_counts"] = warehouse.refresh_database(paths, results_dir)
    write_json(
        results_dir / "summary.json",
        {k: v for k, v in out.items() if isinstance(v, (dict, str, int, float))},
    )
    return out
