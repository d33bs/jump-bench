"""End-to-end run on the synthetic plate: restart, identities and warehouse joins."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jump_bench import pipeline, segmentation, warehouse, workflow
from jump_bench.config import Config, DataPaths

FIELDS = 4
WORKERS = 1


@pytest.fixture
def tuned(config: Config, paths: DataPaths) -> DataPaths:
    """Paths after segmentation tuning."""
    workflow.tune_segmentation(config, paths, workers=1)
    return paths


def _run(
    config: Config, paths: DataPaths, run_id: str = "t1", **options: bool
) -> dict[str, int]:
    ctx = workflow.build_context(
        config,
        paths,
        run_id,
        **options,  # ty: ignore[invalid-argument-type]
    )
    return pipeline.run_fields(ctx, list(ctx.table["image_id"]), WORKERS)


def test_tuning_writes_a_configuration_for_every_representation(
    tuned: DataPaths,
) -> None:
    folder = tuned.warehouse / "segmentation"
    for name in ("seg_dense", "seg_apr_tol016", "seg_apr_tol256"):
        assert (folder / f"{name}.pkl").exists()
        assert (folder / f"{name}.json").exists()
    runs = pd.read_parquet(folder / "segmentation_runs.parquet")
    assert set(runs["segmentation_id"]) == {
        "seg_dense",
        "seg_apr_tol016",
        "seg_apr_tol256",
    }


def test_full_run_writes_conditions_artifacts_and_tables(
    config: Config, tuned: DataPaths
) -> None:
    counts = _run(config, tuned)
    assert counts == {"requested": FIELDS, "skipped": 0, "ok": FIELDS, "failed": 0}
    features = tuned.warehouse / "features"
    conditions = sorted(p.name for p in features.iterdir())
    assert conditions == [
        "A_dense",
        "B_apr_tol016",
        "B_apr_tol256",
        "C_apr_tol016",
        "C_apr_tol256",
    ]
    records = warehouse.read_done_records(tuned.warehouse / "runs" / "t1")
    assert len(records["field_status"]) == FIELDS
    assert not records.get("failures")
    kinds = {row["kind"] for row in records["image_artifacts"]}
    assert {"jpeg_preview", "jpeg_overlay", "apr", "mask", "features"} <= kinds
    fidelity = pd.DataFrame(records["apr_fidelity"])
    assert (fidelity["max_abs_error"] <= fidelity["tolerance"]).all()


def test_rerun_skips_completed_fields(config: Config, tuned: DataPaths) -> None:
    _run(config, tuned)
    second = _run(config, tuned)
    assert second["skipped"] == FIELDS
    assert second["ok"] == 0


def test_rerun_redoes_a_failed_field(config: Config, tuned: DataPaths) -> None:
    _run(config, tuned)
    run_dir = tuned.warehouse / "runs" / "t1" / "done"
    victim = sorted(run_dir.glob("*.json"))[0]
    payload = json.loads(victim.read_text())
    payload["tables"]["field_status"][0]["status"] = "failed"
    victim.write_text(json.dumps(payload))
    again = _run(config, tuned)
    assert again["ok"] == 1
    assert again["skipped"] == FIELDS - 1


def test_object_identities_match_across_conditions(
    config: Config, tuned: DataPaths
) -> None:
    _run(config, tuned)
    base = tuned.warehouse / "features"
    image_id = sorted(p.stem for p in (base / "A_dense" / "Nuclei").glob("*.parquet"))[
        0
    ]
    a = pd.read_parquet(base / "A_dense" / "Nuclei" / f"{image_id}.parquet")
    b = pd.read_parquet(base / "B_apr_tol016" / "Nuclei" / f"{image_id}.parquet")
    assert list(a["object_id"]) == list(b["object_id"])  # B reuses A's masks
    masks = segmentation.load_masks(
        tuned.warehouse
        / "masks"
        / "seg_dense"
        / image_id.split("__")[1]
        / f"{image_id}.npz"
    )
    assert sorted(set(np.unique(masks["Nuclei"])) - {0}) == list(a["object_id"])
    assert set(a.columns) >= {"condition_id", "image_id", "object_id", "AreaShape_Area"}


def test_warehouse_tables_join(config: Config, tuned: DataPaths) -> None:
    _run(config, tuned)
    run_dir = tuned.warehouse / "runs" / "t1"
    tables = warehouse.read_done_records(run_dir)
    extra = {"images": warehouse.images_table(config, tuned)}
    warehouse.write_tables(tuned.warehouse, tables, extra)
    counts = warehouse.build_database(
        tuned.warehouse, tuned.warehouse / warehouse.DATABASE
    )
    assert counts["images"] == FIELDS
    connection = warehouse.connect(tuned)
    n_objects = connection.execute(  # ty: ignore[not-subscriptable]
        "SELECT count(*) FROM objects "
        "WHERE segmentation_id = 'seg_dense' AND compartment = 'Nuclei'",
    ).fetchone()[0]
    n_joined = connection.execute(  # ty: ignore[not-subscriptable]
        "SELECT count(*) FROM images i JOIN objects o USING (image_id) "
        "JOIN engineered_features_nuclei f "
        "ON f.image_id = o.image_id AND f.object_id = o.object_id "
        "WHERE o.segmentation_id = 'seg_dense' AND o.compartment = 'Nuclei' "
        "AND f.condition_id = 'A_dense'",
    ).fetchone()[0]
    assert n_objects == n_joined > 0
    artifact_bytes = connection.execute(  # ty: ignore[not-subscriptable]
        "SELECT sum(bytes) FROM image_artifacts WHERE kind = 'apr'"
    ).fetchone()[0]
    assert artifact_bytes > 0
    manifest = warehouse.warehouse_manifest(tuned)
    assert "features" in manifest["artifacts"]


def test_skip_features_still_records_quality_and_apr(
    config: Config, tuned: DataPaths
) -> None:
    _run(config, tuned, run_id="q1", skip_features=True)
    records = warehouse.read_done_records(tuned.warehouse / "runs" / "q1")
    assert not (tuned.warehouse / "features").exists() or not list(
        (tuned.warehouse / "features").rglob("*.parquet")
    )
    sources = {row["source"] for row in records["image_quality"]}
    assert sources == {"cp_anywhere", "dogscope"}
    reps = {row["representation_id"] for row in records["image_quality"]}
    assert reps == {"dense", "apr_tol016", "apr_tol256"}


def test_pending_fields_ignores_missing_directory(tmp_path: Path) -> None:
    assert pipeline.pending_fields(tmp_path, "none", ["a", "b"]) == ["a", "b"]
