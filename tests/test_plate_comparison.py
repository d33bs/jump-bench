"""Plate-to-plate comparison on small synthetic result tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from jump_bench import plate_comparison, reporting


def _decision(storage: float, fidelity: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "condition": ["B_apr_tol016", "B_apr_tol256"],
            "median_feature_pearson": [0.99, 0.97],
            "percent_replicating": [60.0, 55.0],
            "storage_ratio_vs_lossless_dense": [0.6, storage],
            "pass_fidelity": [True, fidelity],
            "pass_storage": [False, storage >= 2.0],
        }
    )


def test_verdicts_are_named_and_compared_between_plates() -> None:
    first = {"apr_decision": _decision(1.97, True)}
    second = {"apr_decision": _decision(2.05, True)}
    tables = plate_comparison.compare_tables(first, second)
    table = tables["plate_comparison_decisions"].set_index("condition")
    assert table.loc["B_apr_tol256", "verdict_plate1"] == "fidelity only"
    assert table.loc["B_apr_tol256", "verdict_plate2"] == "passes both"
    assert bool(table.loc["B_apr_tol256", "same_verdict"]) is False
    assert bool(table.loc["B_apr_tol016", "same_verdict"]) is True
    assert table.loc["B_apr_tol256", "storage_ratio_vs_lossless_dense_plate2"] == 2.05


def test_missing_tables_are_skipped_not_invented() -> None:
    tables = plate_comparison.compare_tables(
        {"apr_decision": _decision(1.97, True)},
        {"apr_decision": _decision(1.97, True), "count_agreement": pd.DataFrame()},
    )
    assert set(tables) == {"plate_comparison_decisions"}


def test_metrics_keep_only_selected_features_and_known_pipelines() -> None:
    def metrics(value: float) -> pd.DataFrame:
        rows = [
            ("A_dense", "baseline_selected"),
            ("A_dense", "shared"),
            ("D_published", "baseline_selected"),
            ("B_apr_tol016", "baseline_selected"),
        ]
        return pd.DataFrame(
            [
                {
                    "pipeline": p,
                    "feature_set": f,
                    "median_replicate_correlation": value,
                    "percent_replicating": 50.0,
                    "replicate_map": 0.5,
                    "target_map": 0.1,
                    "n_features": 400,
                    "n_wells": 384,
                }
                for p, f in rows
            ]
        )

    table = plate_comparison.compare_metrics(metrics(0.8), metrics(0.7))
    assert sorted(table["pipeline"]) == ["A_dense", "D_published"]
    row = table.set_index("pipeline").loc["A_dense"]
    assert row["median_replicate_correlation_plate1"] == 0.8
    assert row["median_replicate_correlation_plate2"] == 0.7


def test_report_section_exists_only_when_plates_were_compared() -> None:
    assert reporting.plate_sections({}) == []
    tables = plate_comparison.compare_tables(
        {"apr_decision": _decision(1.97, True)},
        {"apr_decision": _decision(2.05, True)},
    )
    tables["plate_comparison_info"] = pd.DataFrame(
        [{"plate_plate1": "BR1", "plate_plate2": "BR2"}]
    )
    ((title, body, anchor),) = reporting.plate_sections(tables)
    assert "BR1" in title
    assert "BR2" in title
    assert anchor == "plates"
    assert "1 of 2 conditions" in body


def test_other_plate_batch_is_read_from_its_recorded_runs(tmp_path: Path) -> None:
    run = tmp_path / "warehouse" / "runs" / "main_apr"
    run.mkdir(parents=True)
    (run / "experiment.json").write_text(
        # The runs store the dataset block as a JSON string, not as a nested object.
        json.dumps({"dataset": json.dumps({"plate": "BR1", "batch": "Batch12"})})
    )
    assert plate_comparison.recorded_batch(tmp_path / "warehouse") == "Batch12"
    assert plate_comparison.recorded_batch(tmp_path / "missing") == ""


def test_info_table_names_both_plates_and_batches() -> None:
    info = plate_comparison.info_table(("BR1", "Batch12"), ("BR2", "Batch13"))
    assert info.iloc[0].to_dict() == {
        "plate_plate1": "BR1",
        "plate_plate2": "BR2",
        "batch_plate1": "Batch12",
        "batch_plate2": "Batch13",
    }
