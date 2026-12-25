"""Biological evaluation of well-level profiles: agreement, replicates, retrieval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

META = "Metadata_"
FAMILY_PATTERN = {
    "AreaShape": "Morphology (AreaShape)",
    "Intensity": "Intensity",
    "Texture": "Texture",
    "Granularity": "Granularity",
    "RadialDistribution": "Radial distribution",
    "Correlation": "Correlation (colocalization)",
    "Neighbors": "Neighbors",
    "Location": "Location",
    "ImageQuality": "Image quality",
    "Threshold": "Threshold",
    "Count": "Counts",
}
CHANNELS = ("AGP", "DNA", "ER", "Mito", "RNA")
MIN_RELATIVE_DENOMINATOR = 1e-12

HIGH_PEARSON = 0.9  # a feature "agrees" when its well-level Pearson exceeds this
MIN_REPLICATES = 2


def parse_feature(name: str) -> tuple[str, str, str]:
    """Return ``(compartment, family, channel)`` for a profile column name."""
    parts = name.split("_")
    compartment = (
        parts[0] if parts[0] in {"Nuclei", "Cells", "Cytoplasm", "Image"} else "Other"
    )
    family = FAMILY_PATTERN.get(parts[1], parts[1]) if len(parts) > 1 else "Other"
    found = [c for c in CHANNELS if c in parts[2:]]
    channel = "+".join(found) if found else "none"
    return compartment, family, channel


def feature_agreement(
    a: pd.DataFrame, b: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Compare two well-level profiles feature by feature.

    Rows are matched on ``Metadata_Well``. For each feature this reports the
    Pearson and Spearman correlation across wells and the median relative error
    (absolute difference over the larger magnitude of the two values).
    """
    left = a.set_index("Metadata_Well").loc[:, columns]
    right = b.set_index("Metadata_Well").reindex(left.index).loc[:, columns]
    rows = []
    for column in columns:
        x = left[column].to_numpy(dtype=np.float64)
        y = right[column].to_numpy(dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:  # noqa: PLR2004
            pearson = spearman = np.nan
        else:
            pearson = float(np.corrcoef(x[ok], y[ok])[0, 1])
            spearman = float(stats.spearmanr(x[ok], y[ok]).statistic)
        scale = np.maximum(np.abs(x[ok]), np.abs(y[ok]))
        relative = np.abs(x[ok] - y[ok]) / np.maximum(scale, MIN_RELATIVE_DENOMINATOR)
        compartment, family, channel = parse_feature(column)
        rows.append(
            {
                "feature": column,
                "compartment": compartment,
                "family": family,
                "channel": channel,
                "pearson": pearson,
                "spearman": spearman,
                "median_relative_error": float(np.median(relative))
                if ok.any()
                else np.nan,
                "n_wells": int(ok.sum()),
            },
        )
    return pd.DataFrame(rows)


def summarize_agreement(agreement: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Median agreement by feature group."""
    return (
        agreement.groupby(by)
        .agg(
            n_features=("feature", "size"),
            median_pearson=("pearson", "median"),
            median_spearman=("spearman", "median"),
            median_relative_error=("median_relative_error", "median"),
            fraction_pearson_above_0_9=(
                "pearson",
                lambda v: (
                    float(np.mean(v.dropna() > HIGH_PEARSON))
                    if v.notna().any()
                    else np.nan
                ),
            ),
        )
        .reset_index()
    )


def correlation_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Well-by-well Pearson correlation of profile rows."""
    values = frame[columns].to_numpy(dtype=np.float64)
    values = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    values = values / np.where(norms == 0, 1.0, norms)
    return values @ values.T


@dataclass(frozen=True)
class ReplicateResult:
    """Replicate consistency of perturbations measured on one profile set."""

    median_replicate_correlation: float
    null_threshold: float
    percent_replicating: float
    n_perturbations: int
    per_perturbation: pd.DataFrame


def replicate_consistency(
    frame: pd.DataFrame,
    columns: list[str],
    seed: int = 0,
    n_null: int = 1000,
    quantile: float = 0.95,
    perturbation_column: str = "Metadata_JCP2022",
    exclude: set[str] | None = None,
) -> ReplicateResult:
    """Percent replicating against a matched null.

    For each perturbation with at least two wells, the score is the median
    pairwise Pearson correlation of its wells. The null is the same statistic
    for random groups of unrelated wells of the same size. The threshold is the
    ``quantile`` of the null. With few replicated perturbations the result is
    descriptive, not a generalizable estimate.
    """
    exclude = exclude or set()
    matrix = correlation_matrix(frame, columns)
    labels = frame[perturbation_column].to_numpy()
    rng = np.random.default_rng(seed)
    eligible = [
        p
        for p, n in pd.Series(labels).value_counts().items()
        if n >= MIN_REPLICATES and p not in exclude
    ]
    groups = {p: np.flatnonzero(labels == p) for p in eligible}
    pool = np.array([i for i, p in enumerate(labels) if p not in exclude])
    null_scores = []
    sizes = sorted({len(g) for g in groups.values()}) or [2]
    for _ in range(n_null):
        size = int(rng.choice(sizes))
        pick = rng.choice(pool, size=size, replace=False)
        null_scores.append(_median_pairwise(matrix, pick))
    threshold = float(np.quantile(null_scores, quantile)) if null_scores else np.nan
    rows = [
        {
            "perturbation": p,
            "n_wells": len(g),
            "median_correlation": _median_pairwise(matrix, g),
        }
        for p, g in groups.items()
    ]
    table = pd.DataFrame(rows)
    if table.empty:
        return ReplicateResult(np.nan, threshold, np.nan, 0, table)
    table["replicating"] = table["median_correlation"] > threshold
    return ReplicateResult(
        median_replicate_correlation=float(table["median_correlation"].median()),
        null_threshold=threshold,
        percent_replicating=float(100 * table["replicating"].mean()),
        n_perturbations=len(table),
        per_perturbation=table,
    )


def _median_pairwise(matrix: np.ndarray, indices: np.ndarray) -> float:
    """Median of the off-diagonal entries among ``indices``."""
    sub = matrix[np.ix_(indices, indices)]
    upper = sub[np.triu_indices(len(indices), k=1)]
    return float(np.median(upper))


def mean_average_precision(
    frame: pd.DataFrame,
    columns: list[str],
    positives: np.ndarray,
    seed: int = 0,
    n_permutations: int = 1000,
) -> tuple[float, float, np.ndarray]:
    """Mean average precision for retrieving matching wells by correlation.

    Args:
        frame: Well-level profiles.
        columns: Feature columns.
        positives: Boolean ``(n, n)`` matrix; ``positives[i, j]`` is True when
            well ``j`` is a correct match for query ``i``. The diagonal is
            ignored.
        seed: Seed for the permutation null.
        n_permutations: Number of label permutations for the p-value.

    Returns:
        ``(mean AP, permutation p-value, per-query AP)``. Queries with no
        positives are skipped (their AP is NaN).
    """
    matrix = correlation_matrix(frame, columns)
    n = len(matrix)
    positives = positives.copy()
    np.fill_diagonal(positives, False)

    def score(pos: np.ndarray) -> np.ndarray:
        aps = np.full(n, np.nan)
        for i in range(n):
            if not pos[i].any():
                continue
            order = np.argsort(-np.where(np.arange(n) == i, -np.inf, matrix[i]))
            order = order[order != i]
            hits = pos[i][order]
            precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
            aps[i] = float(precision[hits].mean())
        return aps

    observed = score(positives)
    mean_ap = float(np.nanmean(observed))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        null.append(float(np.nanmean(score(positives[np.ix_(perm, perm)]))))
    p_value = float((1 + np.sum(np.array(null) >= mean_ap)) / (1 + n_permutations))
    return mean_ap, p_value, observed


def same_label_matrix(labels: np.ndarray) -> np.ndarray:
    """Boolean matrix of wells that share a (non-missing) label."""
    series = pd.Series(labels)
    same = labels[:, None] == labels[None, :]
    missing = series.isna().to_numpy()
    same[missing, :] = False
    same[:, missing] = False
    return same


def shared_target_matrix(target_lists: pd.Series) -> np.ndarray:
    """Boolean matrix of wells whose compounds share at least one annotated target."""
    sets = [
        set(str(v).split("|")) if isinstance(v, str) and v else set()
        for v in target_lists
    ]
    n = len(sets)
    result = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and sets[i] & sets[j]:
                result[i, j] = True
    return result


def similarity_matrix_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of the off-diagonal entries of two similarity matrices."""
    upper = np.triu_indices(len(a), k=1)
    return float(np.corrcoef(a[upper], b[upper])[0, 1])


def control_separation(
    frame: pd.DataFrame, columns: list[str], control_mask: np.ndarray
) -> dict[str, float]:
    """How well negative-control wells separate from the other wells.

    Uses the distance of each well to the median control profile. Reports the
    area under the ROC curve for telling controls from others (0.5 means no
    separation, 1 means perfect) and the ratio of median distances. Control
    wells are scored with leave-one-out medians.
    """
    values = frame[columns].to_numpy(dtype=np.float64)
    control_idx = np.flatnonzero(control_mask)
    distances = np.zeros(len(values))
    center = np.median(values[control_idx], axis=0)
    for i in range(len(values)):
        ref = (
            np.median(values[[j for j in control_idx if j != i]], axis=0)
            if control_mask[i]
            else center
        )
        distances[i] = float(np.linalg.norm(values[i] - ref))
    scores_other = distances[~control_mask]
    scores_control = distances[control_mask]
    auc = float(
        stats.mannwhitneyu(
            scores_other, scores_control, alternative="greater"
        ).statistic
        / (len(scores_other) * len(scores_control))
    )
    return {
        "control_auc": auc,
        "median_distance_other": float(np.median(scores_other)),
        "median_distance_control": float(np.median(scores_control)),
    }


def bootstrap_interval(
    values: np.ndarray,
    statistic: str = "median",
    seed: int = 0,
    n_boot: int = 2000,
) -> tuple[float, float]:
    """Percentile 95% interval by resampling perturbation-level values."""
    values = values[np.isfinite(values)]
    if len(values) < 2:  # noqa: PLR2004
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    function = np.median if statistic == "median" else np.mean
    draws = [
        function(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ]
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


PAIRED_METRICS = {
    "percent_replicating": ("replicating", lambda v: 100.0 * float(np.mean(v))),
    "median_replicate_correlation": ("median_correlation", np.median),
    "mean_ap_per_perturbation": ("mean_ap", np.nanmean),
}


def paired_drops(
    per_perturbation: pd.DataFrame,
    reference: str,
    feature_set: str,
    seed: int = 0,
    n_boot: int = 2000,
) -> pd.DataFrame:
    """Drop of each metric against a reference pipeline, with a paired bootstrap.

    Both pipelines share the same replicated perturbations, so each bootstrap
    draw resamples perturbations once and scores both on the same draw. The
    drop is ``reference - pipeline`` (positive means the pipeline is worse).
    The interval is the 2.5th to 97.5th percentile of the drops. mean AP here
    averages perturbation-level AP, so it can differ slightly from the well-level
    ``replicate_map`` in the metrics table.
    """
    table = per_perturbation[per_perturbation["feature_set"] == feature_set]
    base = table[table["pipeline"] == reference].set_index("perturbation")
    rng = np.random.default_rng(seed)
    rows = []
    for name in sorted(set(table["pipeline"]) - {reference}):
        other = table[table["pipeline"] == name].set_index("perturbation")
        common = base.index.intersection(other.index)
        if len(common) < 2:  # noqa: PLR2004
            continue
        a, b = base.loc[common], other.loc[common]
        draws = rng.integers(0, len(common), size=(n_boot, len(common)))
        for metric, (column, function) in PAIRED_METRICS.items():
            x = a[column].to_numpy(dtype=np.float64)
            y = b[column].to_numpy(dtype=np.float64)
            observed = float(function(x) - function(y))
            boot = np.array([function(x[i]) - function(y[i]) for i in draws])
            rows.append(
                {
                    "pipeline": name,
                    "reference": reference,
                    "metric": metric,
                    "n_perturbations": len(common),
                    "drop": observed,
                    "ci_low": float(np.nanquantile(boot, 0.025)),
                    "ci_high": float(np.nanquantile(boot, 0.975)),
                    "fraction_draws_with_drop": float(np.nanmean(boot > 0)),
                }
            )
    return pd.DataFrame(rows)


def spatial_effects(
    frame: pd.DataFrame, columns: list[str], n_components: int = 5
) -> dict[str, float]:
    """How much of the leading profile variation tracks plate position.

    Fits the first principal components against row, column and an edge flag
    with ordinary least squares and reports the mean R-squared.
    """
    from sklearn.decomposition import PCA

    values = frame[columns].to_numpy(dtype=np.float64)
    values = values - values.mean(axis=0)
    components = PCA(n_components=n_components, random_state=0).fit_transform(values)
    row = (
        frame["Metadata_Row"]
        .map(lambda r: ord(str(r)) - ord("A"))
        .to_numpy(dtype=np.float64)
    )
    col = frame["Metadata_Col"].to_numpy(dtype=np.float64)
    edge = ((row == 0) | (row == row.max()) | (col == 1) | (col == col.max())).astype(
        np.float64
    )
    design = np.column_stack([np.ones(len(row)), row, col, edge])
    r2 = []
    for k in range(n_components):
        coefficients, *_ = np.linalg.lstsq(design, components[:, k], rcond=None)
        residual = components[:, k] - design @ coefficients
        total = np.sum((components[:, k] - components[:, k].mean()) ** 2)
        r2.append(1 - float(np.sum(residual**2) / total) if total else np.nan)
    return {"mean_r2_position": float(np.nanmean(r2)), "r2_pc1_position": r2[0]}
