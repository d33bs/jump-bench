"""Source tables, manifests and image loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jump_bench import data, reference
from jump_bench.config import Config, DataPaths, channel_names

PIXEL = 1000.0


def test_image_ids_are_stable() -> None:
    assert data.image_id_for("P1", "A01", 3) == "P1__A01__s03"


def test_source_key_maps_below_raw(tmp_path: Path) -> None:
    local = data.source_key_to_local(
        "s3://bucket/cpg/source_4/images/x.tiff", "cpg", tmp_path
    )
    assert local == tmp_path / "source_4/images/x.tiff"
    with pytest.raises(ValueError, match="outside"):
        data.source_key_to_local("s3://bucket/other/x.tiff", "cpg", tmp_path)


def test_image_table_lists_every_field_and_channel(
    config: Config, paths: DataPaths
) -> None:
    table = data.load_image_table(config, paths)
    assert len(table) == 4
    assert table["image_id"].is_unique
    assert set(table["well"]) == {"A01", "A02"}
    for name in channel_names(config):
        assert all(Path(p).exists() for p in table[f"path_{name}"])


def test_read_field_returns_uint16_planes(config: Config, paths: DataPaths) -> None:
    table = data.load_image_table(config, paths)
    result = data.read_field(table.iloc[0], channel_names(config))
    assert set(result.images) == {"AGP", "DNA"}
    assert all(image.dtype == np.uint16 for image in result.images.values())
    assert result.bytes_read > 0


def test_illumination_divides_after_scaling() -> None:
    image = np.full((8, 8), 20000, dtype=np.uint16)
    function = np.full((8, 8), 2.0, dtype=np.float32)
    corrected = data.illumination_correct(image, function)
    assert corrected.dtype == np.float64
    assert np.allclose(corrected, 20000 / 65535 / 2)


def test_plate_wells_annotate_every_well(config: Config, paths: DataPaths) -> None:
    wells = reference.plate_wells(config, paths)
    assert list(wells["well"]) == ["A01", "A02"]
    assert wells.set_index("well").loc["A01", "is_negative_control"]
    assert wells.set_index("well").loc["A02", "pert_iname"] == "jcp2022_treat"


def test_manifest_status_classification() -> None:
    base = {
        "local_size": 10,
        "s3_size": 10,
        "etag_kind": "md5",
        "md5": "a",
        "s3_etag": "a",
    }
    assert data._status(base) == "ok"  # ty: ignore[invalid-argument-type]
    assert data._status({**base, "local_size": None}) == "missing"
    assert data._status({**base, "s3_size": 11}) == "size_mismatch"
    assert data._status({**base, "md5": "b"}) == "etag_mismatch"
    assert data._status({**base, "etag_kind": "multipart", "md5": "b"}) == "ok"
    assert data._status({**base, "s3_size": float("nan")}) == "not_in_s3_listing"


def test_summary_flags_incomplete_manifest() -> None:
    manifest = pd.DataFrame({"status": ["ok", "missing"], "local_size": [5, None]})
    summary = data.summarize_manifest(manifest, expected=2)
    assert not summary["complete"]
    assert summary["total_bytes"] == 5
    complete = data.summarize_manifest(
        pd.DataFrame({"status": ["ok", "ok"], "local_size": [1, 2]}), expected=2
    )
    assert complete["complete"]


def test_hash_file_matches_known_digest(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    sha, md5, size = data.hash_file(path)
    assert sha.startswith("ba7816bf")
    assert md5 == "900150983cd24fb0d6963f7d28e17f72"
    assert size == 3


def test_shared_root_supplies_the_inputs_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jump_bench.config import DataPaths

    monkeypatch.setenv("JUMP_BENCH_DATA_DIR", str(tmp_path / "new"))
    monkeypatch.setenv("JUMP_BENCH_SHARED_DIR", str(tmp_path / "old"))
    paths = DataPaths.from_env()
    assert paths.raw == tmp_path / "old" / "raw"
    assert paths.reference == tmp_path / "old" / "reference"
    assert paths.models == tmp_path / "old" / "models"
    assert paths.warehouse == tmp_path / "new" / "warehouse"
    assert paths.reports == tmp_path / "new" / "reports"
    monkeypatch.delenv("JUMP_BENCH_SHARED_DIR")
    assert DataPaths.from_env().raw == tmp_path / "new" / "raw"


def test_apr_tolerances_override_only_the_apr_settings(config: Config) -> None:
    from jump_bench.config import with_apr_tolerances

    swept = with_apr_tolerances(config, "128, 1024")
    assert [c["id"] for c in swept["apr"]["configs"]] == ["apr_tol128", "apr_tol1024"]
    assert [c["tolerance"] for c in swept["apr"]["configs"]] == [128, 1024]
    assert swept["dataset"] == config["dataset"]
    assert "apr_tol128" not in [c["id"] for c in config["apr"]["configs"]]  # untouched


def test_config_path_comes_from_the_argument_then_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jump_bench.config import CONFIG_ENV, load_config

    other = tmp_path / "other.yaml"
    other.write_text("experiment_id: other\n", encoding="utf-8")
    monkeypatch.delenv(CONFIG_ENV, raising=False)
    assert load_config()["experiment_id"].startswith("cpg0016")
    monkeypatch.setenv(CONFIG_ENV, str(other))
    assert load_config()["experiment_id"] == "other"
    assert load_config(None)["experiment_id"] == "other"
    default = Path(__file__).resolve().parents[1] / "configs" / "cpg0016_plate.yaml"
    assert load_config(default)["experiment_id"].startswith("cpg0016")
