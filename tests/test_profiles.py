"""Aggregation and normalization with PyCytominer on synthetic feature tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from jump_bench import features, profiles
from jump_bench.config import Config

PLATE = "P"


def _write(base: Path, condition: str, well: str, site: int, offset: float) -> None:
    image_id = f"{PLATE}__{well}__s{site:02d}"
    for scope in profiles.SCOPES:
        frame = pd.DataFrame(
            {
                "AreaShape_Area": [100.0 + offset, 120.0 + offset, 140.0 + offset],
                "Intensity_MeanIntensity_DNA": [0.1 + offset / 1000] * 3,
            },
            index=pd.Index([1, 2, 3], name="object_id"),
        )
        features.write_parquet(
            features.to_parquet_frame(frame, condition, image_id),
            base / condition / scope / f"{image_id}.parquet",
        )
    image = pd.DataFrame(
        [{"condition_id": condition, "image_id": image_id, "Count_Nuclei": 3.0}]
    )
    features.write_parquet(image, base / condition / "Image" / f"{image_id}.parquet")


def test_condition_ids_list_baseline_then_b_then_c(config: Config) -> None:
    assert profiles.condition_ids(config) == [
        "A_dense",
        "B_apr_tol016",
        "B_apr_tol256",
        "C_apr_tol016",
        "C_apr_tol256",
    ]


def test_well_population_prefixes_compartments_and_joins_image_columns(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "A_dense", "A01", 1, 0.0)
    _write(tmp_path, "A_dense", "A01", 2, 10.0)
    population = profiles.well_population(tmp_path, "A_dense", "A01", PLATE)
    assert len(population) == 6
    assert {
        "Nuclei_AreaShape_Area",
        "Cells_AreaShape_Area",
        "Cytoplasm_AreaShape_Area",
        "Image_Count_Nuclei",
    } <= set(population.columns)
    assert set(population["Metadata_Well"]) == {"A01"}


def test_aggregation_averages_cells(tmp_path: Path) -> None:
    for site, offset in ((1, 0.0), (2, 10.0)):
        _write(tmp_path, "A_dense", "A01", site, offset)
    result = profiles._aggregate_well(
        (str(tmp_path), "A_dense", "A01", PLATE, "mean", frozenset())
    )
    assert result["Metadata_Well"].iloc[0] == "A01"
    assert np.isclose(result["Cells_AreaShape_Area"].iloc[0], 125.0)
    assert result["Metadata_Count_Cells"].iloc[0] == 6


def _well_frame(values: np.ndarray, control_rows: int) -> pd.DataFrame:
    frame = pd.DataFrame(
        values, columns=["Cells_AreaShape_Area", "Cells_Intensity_MeanIntensity_DNA"]
    )
    frame.insert(0, "Metadata_Well", [f"W{i}" for i in range(len(frame))])
    frame.insert(
        1,
        "Metadata_JCP2022",
        ["NEG"] * control_rows + [f"T{i}" for i in range(len(frame) - control_rows)],
    )
    return frame


def test_baseline_fitted_normalization_keeps_shifts_visible() -> None:
    rng = np.random.default_rng(0)
    base = _well_frame(rng.normal(10, 1, size=(12, 2)), control_rows=6)
    shifted = base.copy()
    shifted["Cells_AreaShape_Area"] += 5
    result = profiles.normalize_to_baseline({"A": base, "B": shifted}, "A", "NEG")
    assert set(result) == {"A", "B"}
    own_b = profiles.normalize_own(shifted, "NEG")
    gap = (
        result["B"]["Cells_AreaShape_Area"].mean()
        - result["A"]["Cells_AreaShape_Area"].mean()
    )
    assert gap > 2
    assert abs(own_b["Cells_AreaShape_Area"].mean()) < abs(gap)


def test_drop_unusable_removes_nonfinite_columns() -> None:
    frame = _well_frame(
        np.array([[1.0, np.nan], [2.0, 3.0], [3.0, 4.0]]), control_rows=1
    )
    cleaned = profiles.drop_unusable(frame)
    assert profiles.feature_columns(cleaned) == ["Cells_AreaShape_Area"]


def test_features_without_a_control_scale_are_dropped_before_normalizing() -> None:
    rng = np.random.default_rng(1)
    frame = _well_frame(rng.normal(10, 1, size=(12, 2)), control_rows=6)
    frame["Image_Intensity_PercentMaximal_DNA"] = 8.6e-5  # same in every control
    frame.loc[8, "Image_Intensity_PercentMaximal_DNA"] = 9.0e-5  # one odd well
    frame["Cells_Zero_Scale"] = 0.0
    for fit in (
        profiles.normalize_to_baseline({"A": frame}, "A", "NEG")["A"],
        profiles.normalize_own(frame, "NEG"),
    ):
        columns = profiles.feature_columns(fit)
        assert "Image_Intensity_PercentMaximal_DNA" not in columns
        assert "Cells_Zero_Scale" not in columns
        assert fit[columns].abs().to_numpy().max() < 100
    assert profiles.degenerate_features(frame, "NEG") == [
        "Cells_Zero_Scale",
        "Image_Intensity_PercentMaximal_DNA",
    ]
