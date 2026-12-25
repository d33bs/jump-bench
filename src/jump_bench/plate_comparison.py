"""Compare the results of two plates run with the same settings and thresholds.

Everything here reads result tables that ``jump-bench analyze`` (and the MorphEm
analysis) already wrote for each plate. The plates have different images, so no
feature values are compared one by one: the question is whether the verdicts and
the headline numbers repeat on a second plate.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from jump_bench import run_comparison

SUFFIXES = ("_plate1", "_plate2")
DECISION_COLUMNS = (
    "median_feature_pearson",
    "fraction_features_pearson_above_0_9",
    "percent_replicating",
    "baseline_percent_replicating",
    "median_replicate_correlation",
    "replicate_map",
    "baseline_replicate_map",
    "storage_ratio_vs_lossless_dense",
    "pass_fidelity",
    "pass_storage",
)
MORPHEM_COLUMNS = (
    "median_cell_cosine",
    "median_well_profile_correlation",
    "percent_replicating",
    "replicate_map",
    "storage_ratio_vs_lossless_dense",
    "pass_fidelity",
    "pass_storage",
)
METRIC_PIPELINES = ("A_dense", "A_dense_unflagged", "A_dense_subset", "D_published")
SELECTED = "baseline_selected"


def side_by_side(
    first: pd.DataFrame, second: pd.DataFrame, key: str, columns: tuple[str, ...]
) -> pd.DataFrame:
    """Join two tables on ``key`` and keep ``columns`` from each, suffixed by plate."""
    left = first[[key, *[c for c in columns if c in first.columns]]]
    right = second[[key, *[c for c in columns if c in second.columns]]]
    return left.merge(right, on=key, how="outer", suffixes=SUFFIXES)


def verdict_label(row: pd.Series) -> str:
    """Name the verdict of one plate, for example ``fidelity only``."""
    fidelity = bool(row["pass_fidelity"])
    storage = bool(row["pass_storage"])
    if fidelity and storage:
        return "passes both"
    if fidelity:
        return "fidelity only"
    if storage:
        return "storage only"
    return "fails both"


def with_verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """Add a readable verdict per plate and whether the two plates agree."""
    out = table.copy()
    for suffix in SUFFIXES:
        columns = {
            "pass_fidelity": f"pass_fidelity{suffix}",
            "pass_storage": f"pass_storage{suffix}",
        }
        if not all(c in out.columns for c in columns.values()):
            return out
        out[f"verdict{suffix}"] = out.apply(
            lambda row, cols=columns: verdict_label(
                pd.Series({k: row[v] for k, v in cols.items()})
            ),
            axis=1,
        )
    out["same_verdict"] = out["verdict_plate1"] == out["verdict_plate2"]
    return out


def compare_metrics(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Profile metrics of the baseline-selected features, per pipeline, side by side."""
    keep = first["feature_set"].eq(SELECTED), second["feature_set"].eq(SELECTED)
    table = run_comparison.compare_metrics(first[keep[0]], second[keep[1]])
    table = table.rename(
        columns={
            c: c.replace("_prev", SUFFIXES[0]).replace("_cur", SUFFIXES[1])
            for c in table.columns
        }
    )
    return table[table["pipeline"].isin(METRIC_PIPELINES)].reset_index(drop=True)


def compare_tables(
    first: dict[str, pd.DataFrame], second: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Every comparison table that both plates have the inputs for."""
    out: dict[str, pd.DataFrame] = {}
    if "apr_decision" in first and "apr_decision" in second:
        out["plate_comparison_decisions"] = with_verdicts(
            side_by_side(
                first["apr_decision"],
                second["apr_decision"],
                "condition",
                DECISION_COLUMNS,
            )
        )
    if "apr_tradeoff" in first and "apr_tradeoff" in second:
        tradeoff = with_verdicts(
            side_by_side(
                first["apr_tradeoff"],
                second["apr_tradeoff"],
                "condition",
                ("tolerance", *DECISION_COLUMNS),
            )
        )
        tradeoff["tolerance"] = tradeoff["tolerance_plate1"].fillna(
            tradeoff["tolerance_plate2"]
        )
        out["plate_comparison_tradeoff"] = tradeoff.sort_values("tolerance").drop(
            columns=["tolerance_plate1", "tolerance_plate2"]
        )
    if "profile_metrics" in first and "profile_metrics" in second:
        out["plate_comparison_metrics"] = compare_metrics(
            first["profile_metrics"], second["profile_metrics"]
        )
    if "count_agreement" in first and "count_agreement" in second:
        out["plate_comparison_counts"] = side_by_side(
            first["count_agreement"],
            second["count_agreement"],
            "wells",
            (
                "n_wells",
                "pearson",
                "median_ratio",
                "share_within_5_percent",
                "total_ours",
                "total_published",
            ),
        )
    if "morphem_decision" in first and "morphem_decision" in second:
        out["plate_comparison_morphem"] = with_verdicts(
            side_by_side(
                first["morphem_decision"],
                second["morphem_decision"],
                "condition",
                MORPHEM_COLUMNS,
            )
        )
    if "agreement_summary" in first and "agreement_summary" in second:
        out["plate_comparison_published"] = published_by_family(
            first["agreement_summary"], second["agreement_summary"]
        )
    return out


def published_by_family(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Agreement of our baseline profiles with the published ones, by feature family."""

    def pick(frame: pd.DataFrame) -> pd.DataFrame:
        rows = frame[
            (frame["comparison"] == "A_dense vs D_published")
            & (frame["group"] == "family")
        ]
        return rows.rename(columns={"value": "family"})

    return side_by_side(
        pick(first), pick(second), "family", ("n_features", "median_pearson")
    )


def read_results(folder: Path, names: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Read the named result tables that exist in ``folder``."""
    return {
        n: pd.read_csv(folder / f"{n}.csv")
        for n in names
        if (folder / f"{n}.csv").exists()
    }


def recorded_batch(warehouse: Path) -> str:
    """Return the batch a plate's runs recorded, or an empty string if none did."""
    for path in sorted(warehouse.glob("runs/*/experiment.json")):
        dataset = json.loads(path.read_text()).get("dataset", {})
        if isinstance(dataset, str):  # runs store this block as a JSON string
            dataset = json.loads(dataset)
        batch = dataset.get("batch")
        if batch:
            return str(batch)
    return ""


def info_table(first: tuple[str, str], second: tuple[str, str]) -> pd.DataFrame:
    """One row naming both plates and their batches, each as ``(plate, batch)``."""
    return pd.DataFrame(
        [
            {
                "plate_plate1": first[0],
                "plate_plate2": second[0],
                "batch_plate1": first[1],
                "batch_plate2": second[1],
            }
        ]
    )


COMPARED = (
    "apr_decision",
    "profile_metrics",
    "count_agreement",
    "morphem_decision",
    "agreement_summary",
    "apr_tradeoff",
)
