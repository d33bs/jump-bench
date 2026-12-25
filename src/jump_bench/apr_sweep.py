"""Exploratory sweep of extra APR tolerances (condition B only).

The main run measures four tolerances. This module scores more tolerances against
the same baseline, with the same normalization, feature set, metrics and
thresholds. The segmenters are not tuned for the sweep, so only condition B (the
baseline's masks) is covered. Nothing here changes the main decision.

The main analysis must have run first: it writes the baseline profiles that the
sweep reuses. Results go to separate ``apr_sweep_*`` tables.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from jump_bench import (
    analysis,
    data,
    evaluation,
    profiles,
    reference,
    summaries,
    workflow,
)
from jump_bench import warehouse as warehouse_module
from jump_bench.config import Config, DataPaths, with_apr_tolerances

SWEEP_FEATURE_SET = "baseline_selected"


def best_operation(results_dir: Path) -> str:
    """Aggregation (mean or median) that the main analysis chose."""
    choice = pd.read_csv(results_dir / "aggregation_choice.csv")
    return str(
        choice.sort_values("median_pearson", ascending=False)["operation"].iloc[0]
    )


def sweep_storage(
    config: Config, paths: DataPaths, run_ids: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Storage summary of the sweep settings over every field of the given runs.

    Returns ``(storage table, apr_fidelity rows)``.
    """
    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        records = warehouse_module.read_done_records(paths.warehouse / "runs" / run_id)
        rows.extend(records.get("apr_fidelity", []))
    fidelity = pd.DataFrame(rows)
    ids = {c["id"] for c in config["apr"]["configs"]}
    fidelity = fidelity[fidelity["apr_id"].isin(ids)]
    baselines = pd.read_parquet(
        paths.warehouse / warehouse_module.TABLE_DIR / "storage_baselines.parquet"
    )
    baselines = baselines[baselines["image_id"].isin(set(fidelity["image_id"]))]
    artifacts = pd.DataFrame({"kind": [], "channel": [], "bytes": []})
    return summaries.storage_summary(baselines, fidelity, artifacts), fidelity


def tradeoff_table(main: pd.DataFrame, sweep: pd.DataFrame) -> pd.DataFrame:
    """Condition B of the main settings and of the sweep in one table by tolerance."""
    keep = [
        "condition",
        "tolerance",
        "storage_ratio_vs_lossless_dense",
        "median_feature_pearson",
        "percent_replicating",
        "baseline_percent_replicating",
        "median_replicate_correlation",
        "baseline_median_replicate_correlation",
        "replicate_map",
        "baseline_replicate_map",
        "pass_fidelity",
        "pass_storage",
    ]
    both = pd.concat([main.assign(source="main"), sweep.assign(source="sweep")])
    both = both[both["condition"].str.startswith("B_")]
    both = both[[*keep, "source"]].drop_duplicates("condition", keep="last")
    both["map_drop"] = both["baseline_replicate_map"] - both["replicate_map"]
    return both.sort_values("tolerance").reset_index(drop=True)


def run_sweep_analysis(  # noqa: PLR0915
    config: Config,
    paths: DataPaths,
    tolerances: str | tuple[int, ...] | int,
    run_ids: list[str],
    results_dir: Path,
    workers: int = 8,
    log: Callable[[str], None] = print,
) -> dict[str, pd.DataFrame]:
    """Score extra tolerances against the baseline and write ``apr_sweep_*`` tables."""
    sweep = with_apr_tolerances(config, tolerances)
    control = config["dataset"]["negative_control_jcp"]
    plate = config["dataset"]["plate"]
    wells_meta = reference.plate_wells(config, paths)
    table = data.load_image_table(config, paths)
    apr_fields = workflow.apr_feature_fields(config, table, wells_meta)
    operation = best_operation(results_dir)
    folder = analysis.profile_dir(paths)

    log("baseline profiles")
    raw = {
        name: pd.read_parquet(folder / f"raw_{name}_{operation}.parquet")
        for name in (profiles.BASELINE, "A_dense_subset")
    }
    wells = sorted(raw["A_dense_subset"]["Metadata_Well"])
    outside = frozenset(i for i in table["image_id"] if i not in apr_fields)
    log("sweep profiles")
    for cfg in sweep["apr"]["configs"]:
        name = f"B_{cfg['id']}"
        frame = profiles.aggregate_condition(
            sweep,
            paths,
            name,
            wells,
            operation,
            workers=workers,
            exclude_images=outside,
        )
        if frame.empty:
            continue
        frame = profiles.attach_metadata(frame, wells_meta, plate)
        frame.to_parquet(folder / f"raw_{name}_{operation}.parquet", index=False)
        raw[name] = frame

    clean = {k: profiles.drop_unusable(v) for k, v in raw.items()}
    common = set(analysis.shared_columns(clean, list(clean)))
    trimmed = {
        k: v[[c for c in v.columns if c.startswith(profiles.META) or c in common]]
        for k, v in clean.items()
    }
    fitted = profiles.normalize_to_baseline(trimmed, profiles.BASELINE, control)
    selected = profiles.feature_columns(
        pd.read_parquet(folder / "selected_baseline_fit_A_dense.parquet")
    )
    columns = [
        c
        for c in selected
        if c in set(profiles.feature_columns(fitted["A_dense_subset"]))
    ]

    log("metrics")
    metric_rows, per_perturbation, agreement_rows = [], [], []
    seed = int(config["umap"]["seed"])
    for name, frame in fitted.items():
        if name == profiles.BASELINE:
            continue
        row, detail = analysis.evaluate_frame(
            frame, columns, name, SWEEP_FEATURE_SET, control, seed=seed
        )
        metric_rows.append(row)
        if detail is not None:
            per_perturbation.append(detail)
        if name != "A_dense_subset":
            base, other = raw["A_dense_subset"], raw[name]
            shared = sorted(set(base["Metadata_Well"]) & set(other["Metadata_Well"]))
            names = [
                c
                for c in profiles.feature_columns(base)
                if c in set(profiles.feature_columns(other))
            ]
            agreement = evaluation.feature_agreement(
                base[base["Metadata_Well"].isin(shared)],
                other[other["Metadata_Well"].isin(shared)],
                names,
            )
            agreement.insert(0, "comparison", f"A_dense_subset vs {name}")
            agreement_rows.append(agreement)
    metrics = pd.DataFrame(metric_rows)
    drops = (
        evaluation.paired_drops(
            pd.concat(per_perturbation, ignore_index=True),
            "A_dense_subset",
            SWEEP_FEATURE_SET,
            seed=seed,
        )
        if per_perturbation
        else pd.DataFrame()
    )
    storage, _ = sweep_storage(sweep, paths, run_ids)
    decision = analysis.apr_decision(
        sweep,
        metrics,
        pd.concat(agreement_rows, ignore_index=True),
        storage,
    )
    decision = decision[decision["condition"].str.startswith("B_")]
    main_decision = pd.read_csv(results_dir / "apr_decision.csv")
    combined = tradeoff_table(main_decision, decision)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "apr_sweep_metrics": metrics,
        "apr_sweep_paired_drops": drops,
        "apr_sweep_storage": storage,
        "apr_sweep_decision": decision,
        "apr_tradeoff": combined,
    }
    for name, frame in out.items():
        frame.to_csv(results_dir / f"{name}.csv", index=False)
    return out
