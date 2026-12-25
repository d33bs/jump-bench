"""Object crops in several formats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jump_bench import crops, pipeline, workflow
from jump_bench.config import Config, DataPaths
from tests.conftest import make_field


@pytest.fixture
def labels() -> np.ndarray:
    plane = np.zeros((256, 256), dtype=np.uint32)
    plane[40:90, 40:90] = 1
    plane[150:210, 150:210] = 2
    return plane


def test_every_format_is_written_for_every_channel(
    tmp_path: Path, labels: np.ndarray
) -> None:
    raw = make_field(1)
    timings = crops.export_field_crops(raw, labels, "img", tmp_path)
    assert {r["format"] for r in timings} == {
        "jpeg_q85",
        "tiff",
        "apr_tol0000",
        "apr_tol0064",
        "apr_tol0256",
    }
    assert {r["channel"] for r in timings} == {"DNA", "AGP"}
    index = crops.crop_index(tmp_path)
    assert len(index) == len(timings) * 2  # two objects per export call
    assert (index["image_bytes"] > 0).all()
    assert set(index["object_id"]) == {1, 2}


def test_lossless_apr_crop_restores_the_dense_crop(
    tmp_path: Path, labels: np.ndarray
) -> None:
    import cp_anywhere as cp
    from cp_anywhere.object_export import read_objects_parquet

    raw = make_field(2)
    crops.export_field_crops(
        raw, labels, "img", tmp_path, formats=(("apr", {"apr_tolerance": 0}),)
    )
    row = read_objects_parquet(tmp_path / "apr_tol0000" / "DNA").to_pylist()[0]
    restored = cp.decode_apr(row["image_apr"])
    r0, r1, c0, c1 = row["row_min"], row["row_max"], row["col_min"], row["col_max"]
    assert np.array_equal(restored, raw["DNA"][r0 : r1 + 1, c0 : c1 + 1])


def test_crops_for_stored_fields(
    config: Config, paths: DataPaths, tmp_path: Path
) -> None:
    workflow.tune_segmentation(config, paths, workers=1)
    ctx = workflow.build_context(
        config, paths, "c1", skip_features=True, write_apr_files=False
    )
    ids = list(ctx.table["image_id"])[:2]
    pipeline.run_fields(ctx, ids, 1)
    timings, index = crops.export_crops(
        config, paths, ids, tmp_path / "crops", formats=crops.DEFAULT_FORMATS[:1]
    )
    assert set(timings["image_id"]) == set(ids)
    assert set(index["image_id"]) == set(ids)
