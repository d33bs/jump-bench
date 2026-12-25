"""Profile evaluation metrics on synthetic well profiles with known structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jump_bench import evaluation

N_FEATURES = 30
REPLICATE_PERTURBATIONS = 6


def _profiles(noise: float, seed: int = 0) -> pd.DataFrame:
    """Replicated perturbations with distinct signatures, plus singles and controls."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(REPLICATE_PERTURBATIONS):
        signature = rng.normal(0, 1, N_FEATURES)
        for _ in range(2):
            rows.append(
                {
                    "Metadata_JCP2022": f"P{p}",
                    **dict(enumerate(signature + rng.normal(0, noise, N_FEATURES))),
                }
            )
    for p in range(10):
        rows.append(
            {
                "Metadata_JCP2022": f"S{p}",
                **dict(enumerate(rng.normal(0, 1, N_FEATURES))),
            }
        )
    for _ in range(8):
        rows.append(
            {
                "Metadata_JCP2022": "NEG",
                **dict(enumerate(rng.normal(0, 0.3, N_FEATURES))),
            }
        )
    frame = pd.DataFrame(rows)
    frame.columns = [
        "Metadata_JCP2022",
        *[f"Cells_Intensity_MeanIntensity_f{i}" for i in range(N_FEATURES)],
    ]
    frame.insert(0, "Metadata_Well", [f"W{i:02d}" for i in range(len(frame))])
    frame["Metadata_Row"] = "A"
    frame["Metadata_Col"] = np.arange(len(frame)) + 1
    return frame


def _columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if not c.startswith("Metadata_")]


def test_parse_feature_names() -> None:
    assert evaluation.parse_feature("Nuclei_Texture_Contrast_DNA_3_00_256") == (
        "Nuclei",
        "Texture",
        "DNA",
    )
    assert evaluation.parse_feature("Cells_Correlation_Costes_AGP_DNA") == (
        "Cells",
        "Correlation (colocalization)",
        "AGP+DNA",
    )
    assert evaluation.parse_feature("Image_Count_Cells")[0] == "Image"


def test_identical_profiles_agree_perfectly() -> None:
    frame = _profiles(0.1)
    agreement = evaluation.feature_agreement(frame, frame, _columns(frame))
    assert (agreement["pearson"] > 0.999).all()
    assert (agreement["median_relative_error"] == 0).all()


def test_noise_lowers_agreement() -> None:
    frame = _profiles(0.1)
    noisy = frame.copy()
    rng = np.random.default_rng(5)
    noisy[_columns(frame)] += rng.normal(0, 1.0, size=(len(frame), N_FEATURES))
    agreement = evaluation.feature_agreement(frame, noisy, _columns(frame))
    assert agreement["pearson"].median() < 0.9
    summary = evaluation.summarize_agreement(agreement, ["family"])
    assert summary["n_features"].iloc[0] == N_FEATURES


def test_replicates_are_found_when_signal_is_strong_and_not_when_noisy() -> None:
    strong = _profiles(0.2)
    weak = _profiles(8.0)
    good = evaluation.replicate_consistency(
        strong, _columns(strong), n_null=300, exclude={"NEG"}
    )
    bad = evaluation.replicate_consistency(
        weak, _columns(weak), n_null=300, exclude={"NEG"}
    )
    assert good.n_perturbations == REPLICATE_PERTURBATIONS
    assert good.percent_replicating > bad.percent_replicating
    assert good.median_replicate_correlation > bad.median_replicate_correlation


def test_replicate_metrics_report_unavailable_without_replicates() -> None:
    frame = _profiles(0.1).drop_duplicates("Metadata_JCP2022").reset_index(drop=True)
    frame["Metadata_JCP2022"] = [f"U{i}" for i in range(len(frame))]
    result = evaluation.replicate_consistency(frame, _columns(frame), n_null=20)
    assert result.n_perturbations == 0
    assert np.isnan(result.percent_replicating)


def test_retrieval_beats_its_permutation_null() -> None:
    frame = _profiles(0.2)
    positives = evaluation.same_label_matrix(frame["Metadata_JCP2022"].to_numpy())
    ap, p_value, per_query = evaluation.mean_average_precision(
        frame, _columns(frame), positives, n_permutations=100
    )
    assert ap > 0.5
    assert p_value < 0.05
    assert np.isnan(per_query).any()  # singletons have no positives


def test_shared_target_matrix_and_label_matrix() -> None:
    targets = pd.Series(["A|B", "B", None, "C"])
    matrix = evaluation.shared_target_matrix(targets)
    assert matrix[0, 1]
    assert not matrix[0, 3]
    assert not matrix[2].any()
    same = evaluation.same_label_matrix(np.array(["x", "x", np.nan, "y"], dtype=object))
    assert same[0, 1]
    assert not same[2].any()


def test_similarity_agreement_is_one_for_identical_matrices() -> None:
    frame = _profiles(0.1)
    matrix = evaluation.correlation_matrix(frame, _columns(frame))
    assert evaluation.similarity_matrix_agreement(matrix, matrix) == 1.0


def test_controls_separate_from_treatments() -> None:
    frame = _profiles(0.1)
    mask = (frame["Metadata_JCP2022"] == "NEG").to_numpy()
    result = evaluation.control_separation(frame, _columns(frame), mask)
    assert result["control_auc"] > 0.8


def test_bootstrap_interval_contains_the_median() -> None:
    values = np.linspace(0, 1, 40)
    low, high = evaluation.bootstrap_interval(values)
    assert low < np.median(values) < high
    assert np.isnan(evaluation.bootstrap_interval(np.array([1.0]))[0])


def test_spatial_effect_detects_a_column_gradient() -> None:
    frame = _profiles(0.1)
    columns = _columns(frame)
    frame[columns[0]] += 100 * frame["Metadata_Col"] / frame["Metadata_Col"].max()
    effect = evaluation.spatial_effects(frame, columns, n_components=3)
    assert effect["r2_pc1_position"] > 0.5


def test_paired_drops_reports_the_drop_and_an_interval() -> None:
    rng = np.random.default_rng(0)
    perts = [f"P{i}" for i in range(30)]
    good = rng.uniform(0.5, 0.9, size=30)
    table = pd.concat(
        [
            pd.DataFrame(
                {
                    "pipeline": name,
                    "feature_set": "baseline_selected",
                    "perturbation": perts,
                    "median_correlation": corr,
                    "replicating": corr > 0.6,
                    "mean_ap": corr,
                }
            )
            for name, corr in (
                ("A", good),
                ("same", good),
                ("worse", good - 0.2),
            )
        ],
        ignore_index=True,
    )
    result = evaluation.paired_drops(table, "A", "baseline_selected", n_boot=200)
    same = result[result["pipeline"] == "same"].set_index("metric")
    worse = result[result["pipeline"] == "worse"].set_index("metric")
    assert same["drop"].abs().max() == 0
    assert (same["ci_low"] == 0).all()
    assert worse.loc["median_replicate_correlation", "drop"] == pytest.approx(0.2)
    assert worse.loc["median_replicate_correlation", "ci_low"] > 0
    assert worse.loc["mean_ap_per_perturbation", "fraction_draws_with_drop"] == 1.0
