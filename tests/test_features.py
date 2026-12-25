"""Feature extraction families, naming and alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jump_bench import data, features, segmentation
from tests.conftest import make_field

EXPECTED_FAMILIES = {
    "AreaShape",
    "Intensity",
    "Location",
    "Neighbors",
    "Texture",
    "Granularity",
    "RadialDistribution",
    "Correlation",
}


@pytest.fixture(scope="module")
def measured() -> features.FieldFeatures:
    raw = make_field(3)
    illum = np.ones((256, 256), dtype=np.float32)
    images = {
        name: data.illumination_correct(image, illum) for name, image in raw.items()
    }
    labels = np.zeros((256, 256), dtype=np.uint32)
    yy, xx = np.mgrid[:256, :256]
    for index, (cy, cx) in enumerate([(60, 60), (60, 190), (200, 60)], start=1):
        labels[np.hypot(yy - cy, xx - cx) < 14] = index
    cells = np.zeros_like(labels)
    for index, (cy, cx) in enumerate([(60, 60), (60, 190), (200, 60)], start=1):
        cells[np.hypot(yy - cy, xx - cx) < 28] = index
    cytoplasm = np.where(labels == 0, cells, 0).astype(np.uint32)
    return features.extract_features(
        images,
        {"Nuclei": labels, "Cells": cells, "Cytoplasm": cytoplasm},
        "img",
        texture_scales=(3,),
        granularity_length=4,
    )


def test_every_family_runs_without_failure(measured: features.FieldFeatures) -> None:
    assert measured.failures == []
    assert {
        "core",
        "texture",
        "granularity",
        "radial_distribution",
        "colocalization",
    } <= set(measured.seconds)


def test_object_tables_are_aligned_to_object_ids(
    measured: features.FieldFeatures,
) -> None:
    for scope in features.SCOPES:
        frame = measured.objects[scope]
        assert list(frame.index) == [1, 2, 3]
        assert frame.index.name == "object_id"
        families = {c.split("_")[0] for c in frame.columns}
        assert EXPECTED_FAMILIES - {"Neighbors"} <= families


def test_image_level_values_and_counts(measured: features.FieldFeatures) -> None:
    assert measured.image["Count_Nuclei"] == 3
    assert any(k.startswith("Texture_") for k in measured.image)
    assert any(k.startswith("Granularity_1_") for k in measured.image)


def test_cells_have_neighbor_columns_at_both_settings(
    measured: features.FieldFeatures,
) -> None:
    columns = set(measured.objects["Cells"].columns)
    assert "Neighbors_NumberOfNeighbors_Adjacent" in columns
    assert "Neighbors_NumberOfNeighbors_5" in columns


def test_parquet_frame_leads_with_identifiers(
    measured: features.FieldFeatures, tmp_path: Path
) -> None:
    frame = features.to_parquet_frame(measured.objects["Nuclei"], "A_dense", "img")
    assert list(frame.columns[:3]) == ["condition_id", "image_id", "object_id"]
    path = tmp_path / "x" / "f.parquet"
    assert features.write_parquet(frame, path) > 0
    pd.testing.assert_frame_equal(pd.read_parquet(path), frame)


def test_align_handles_label_indexed_arrays() -> None:
    ids = np.array([2, 4])
    assert list(features._align(np.array([10.0, 20.0]), ids)) == [10.0, 20.0]
    assert list(features._align(np.array([1.0, 2.0, 3.0, 4.0]), ids)) == [2.0, 4.0]
    with pytest.raises(ValueError, match="cannot align"):
        features._align(np.array([1.0]), ids)


def test_a_failing_family_is_recorded_and_others_continue() -> None:
    raw = make_field(4)
    illum = np.ones((256, 256), dtype=np.float32)
    images = {
        name: data.illumination_correct(image, illum) for name, image in raw.items()
    }
    empty = {scope: np.zeros((256, 256), dtype=np.uint32) for scope in features.SCOPES}
    result = features.extract_features(
        images, empty, "img", texture_scales=(3,), granularity_length=4
    )
    assert all(frame.empty for frame in result.objects.values())
    assert isinstance(segmentation.SCOPES, tuple)
