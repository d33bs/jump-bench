"""Run comparison on small synthetic tables and feature files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jump_bench import run_comparison


def _write(root: Path, image_id: str, scope: str, frame: pd.DataFrame) -> None:
    folder = root / "features" / "A_dense" / scope
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / f"{image_id}.parquet")


def _objects(shift: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": "f1",
            "object_id": [1, 2, 3],
            "Texture_Contrast_DNA_3_00_256": [1.0, 2.0, 3.0 + shift],
            "Granularity_1_DNA": [0.5, 0.6, 0.7],
            "Intensity_MeanIntensity_DNA": [np.nan, 1.0, 2.0],
        }
    )


def test_feature_differences_find_identical_and_changed_features(
    tmp_path: Path,
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "f1", "Nuclei", _objects(0.0))
    _write(new, "f1", "Nuclei", _objects(3e-9))
    table = run_comparison.feature_differences(old, new, ["f1"], ["A_dense"])
    by_name = table.set_index("feature")
    assert bool(by_name.loc["Granularity_1_DNA", "identical"]) is True
    assert bool(by_name.loc["Intensity_MeanIntensity_DNA", "identical"]) is True
    changed = by_name.loc["Texture_Contrast_DNA_3_00_256"]
    assert bool(changed["identical"]) is False
    assert changed["max_abs_difference"] == pytest.approx(3e-9)
    summary = run_comparison.summarize_feature_differences(table).set_index("family")
    assert summary.loc["Texture", "identical_share"] == 0.0
    assert summary.loc["Granularity", "identical_share"] == 1.0


def test_feature_differences_report_changed_object_sets(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "f1", "Nuclei", _objects(0.0))
    _write(new, "f1", "Nuclei", _objects(0.0).iloc[:2])
    table = run_comparison.feature_differences(old, new, ["f1"], ["A_dense"])
    assert table["feature"].tolist() == ["(objects)"]
    assert "3 against 2" in table["note"].iloc[0]


def test_stage_times_speedup_uses_time_per_call() -> None:
    previous = pd.DataFrame(
        {
            "stage": ["granularity", "texture"],
            "condition_id": "A_dense",
            "calls": [10, 10],
            "total_wall_s": [100.0, 10.0],
            "total_cpu_s": [90.0, 9.0],
        }
    )
    current = pd.DataFrame(
        {
            "stage": ["granularity", "texture"],
            "condition_id": "A_dense",
            "calls": [20, 10],
            "total_wall_s": [40.0, 10.0],
            "total_cpu_s": [36.0, 9.0],
        }
    )
    table = run_comparison.compare_stage_times(previous, current).set_index("stage")
    assert table.loc["granularity", "wall_speedup"] == pytest.approx(5.0)
    assert table.loc["texture", "cpu_speedup"] == pytest.approx(1.0)
    assert table.index[0] == "granularity"


def test_metric_and_decision_comparison_merge_on_keys() -> None:
    metrics = pd.DataFrame(
        {
            "pipeline": ["A", "B"],
            "feature_set": "s",
            "median_replicate_correlation": [0.7, 0.6],
            "percent_replicating": [50.0, 40.0],
            "replicate_map": [0.4, 0.3],
            "target_map": [0.05, 0.04],
            "n_features": [10, 10],
            "n_wells": [5, 5],
        }
    )
    changed = metrics.assign(median_replicate_correlation=[0.8, 0.6])
    table = run_comparison.compare_metrics(metrics, changed)
    assert table["median_replicate_correlation_change"].round(6).tolist() == [0.1, 0.0]
    decisions = pd.DataFrame(
        {"condition": ["B_x"], "pass_fidelity": [True], "pass_storage": [False]}
    )
    merged = run_comparison.compare_decisions(decisions, decisions)
    assert {"pass_fidelity_prev", "pass_fidelity_cur"} <= set(merged.columns)


def test_sample_image_ids_is_seeded(tmp_path: Path) -> None:
    for i in range(10):
        _write(tmp_path, f"f{i}", "Image", pd.DataFrame({"image_id": [f"f{i}"]}))
    first = run_comparison.sample_image_ids(tmp_path, 4, seed=1)
    assert first == run_comparison.sample_image_ids(tmp_path, 4, seed=1)
    assert len(first) == 4


def test_report_section_is_built_only_when_a_comparison_exists() -> None:
    from jump_bench import reporting

    assert reporting.comparison_sections({}) == []
    tables = {
        "run_comparison_info": pd.DataFrame(
            {"label": ["cp-anywhere 0.0.9 <x>"], "fields_compared": [20]}
        ),
        "run_comparison_stage_times": pd.DataFrame(
            {
                "stage": ["features_granularity"],
                "calls_prev": [10],
                "calls_cur": [10],
                "wall_per_call_prev": [200.0],
                "wall_per_call_cur": [30.0],
                "wall_speedup": [6.67],
                "cpu_speedup": [6.0],
            }
        ),
    }
    (title, body, anchor), *rest = reporting.comparison_sections(tables)
    assert not rest
    assert anchor == "comparison"
    assert "&lt;x&gt;" in title or "&lt;x&gt;" in body  # label is escaped
    assert "features_granularity" in body
    assert "20 fields" in body


def test_decision_text_names_what_failed_when_nothing_passes_both() -> None:
    from jump_bench import reporting

    decision = pd.DataFrame(
        {
            "condition": ["B_a", "B_b"],
            "storage_ratio_vs_lossless_dense": [0.9, 3.0],
            "pass_fidelity": [True, False],
            "pass_storage": [False, True],
            "pass_replicate_map": [True, False],
            "pass_percent_replicating": [True, True],
        }
    )
    config = {
        "decision": {
            "min_median_feature_pearson": 0.95,
            "min_fraction_features_pearson_0_9": 0.9,
            "max_drop_percent_replicating": 10.0,
            "max_drop_median_replicate_correlation": 0.05,
            "max_drop_replicate_map": 0.05,
            "min_storage_ratio_vs_lossless_dense": 2.0,
        }
    }
    text = reporting.decision_text(decision, config)
    assert "No condition met both thresholds" in text
    assert "B_b reaches the storage threshold" in text
    assert "replicate map" in text
    assert "0.90" in text


def test_morphem_differences_flag_changed_embeddings(tmp_path: Path) -> None:
    from jump_bench import morphem
    from jump_bench.config import DataPaths

    old, new = DataPaths(tmp_path / "old"), DataPaths(tmp_path / "new")

    def write(paths: DataPaths, bump: float) -> None:
        path = morphem.cells_path(paths, "A_dense", "P__A01__s1")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"object_id": [1, 2], "MorphEm_Feature0_DNA": [0.5, 1.0 + bump]}
        ).to_parquet(path)

    write(old, 0.0)
    write(new, 0.0)
    same = run_comparison.morphem_differences(old, new, ["P__A01__s1"], ["A_dense"])
    assert bool(same["embeddings_identical"].iloc[0]) is True
    write(new, 1e-6)
    changed = run_comparison.morphem_differences(old, new, ["P__A01__s1"], ["A_dense"])
    assert bool(changed["embeddings_identical"].iloc[0]) is False
    assert changed["max_abs_difference"].iloc[0] == pytest.approx(1e-6)
    missing = run_comparison.morphem_differences(old, new, ["P__B02__s1"], ["A_dense"])
    assert bool(missing["embeddings_identical"].iloc[0]) is False
