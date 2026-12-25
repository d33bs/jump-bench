"""MorphEm analysis on synthetic embeddings (no model, no torch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jump_bench import morphem, morphem_analysis, warehouse, workflow
from jump_bench.config import Config, DataPaths
from tests.conftest import NEGATIVE_CONTROL, build_plate

CHANNELS = ["AGP", "DNA"]
WELLS = tuple(f"A{i:02d}" for i in range(1, 9))
JCPS = [
    NEGATIVE_CONTROL,
    NEGATIVE_CONTROL,
    NEGATIVE_CONTROL,
    "JCP2022_P1",
    "JCP2022_P1",
    "JCP2022_P2",
    "JCP2022_P2",
    "JCP2022_S1",
]
SITES = (1, 2)
CELLS = 14
NOISE = {"B_apr_tol016": 0.02, "B_apr_tol256": 2.0}


def test_match_cells_is_one_to_one_and_respects_the_distance() -> None:
    a = np.array([[0.0, 0.0], [10.0, 10.0], [50.0, 50.0]])
    b = np.array([[0.5, 0.0], [10.0, 11.0]])
    ia, ib = morphem_analysis.match_cells(a, b, 5.0)
    assert ia.tolist() == [0, 1]
    assert ib.tolist() == [0, 1]
    # two cells compete for one: the closer wins
    ia, ib = morphem_analysis.match_cells(
        np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.9, 0.0]]), 5.0
    )
    assert ia.tolist() == [1]
    assert ib.tolist() == [0]
    empty = morphem_analysis.match_cells(np.zeros((0, 2)), b, 5.0)
    assert len(empty[0]) == len(empty[1]) == 0


def test_cosine_rows_handles_zero_vectors() -> None:
    a = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    b = np.array([[2.0, 0.0], [1.0, 1.0], [-1.0, -1.0]])
    result = morphem_analysis.cosine_rows(a, b)
    assert result[0] == pytest.approx(1.0)
    assert np.isnan(result[1])
    assert result[2] == pytest.approx(-1.0)


def _write_fields(
    paths: DataPaths, config: Config, table: pd.DataFrame, subset: set
) -> None:
    rng = np.random.default_rng(0)
    names = morphem.feature_names(CHANNELS)
    bases: dict[str, np.ndarray] = {}
    for well, jcp in zip(WELLS, JCPS, strict=True):
        bases.setdefault(jcp, rng.normal(size=len(names)))
    for row in table.to_dict("records"):
        image_id, well = row["image_id"], row["well"]
        base = bases[JCPS[WELLS.index(well)]] + rng.normal(0, 0.1, len(names))
        centers = rng.uniform(20, 230, size=(CELLS, 2))
        features = base + rng.normal(0, 0.3, size=(CELLS, len(names)))
        meta = pd.DataFrame(
            {
                "object_id": np.arange(1, CELLS + 1),
                "center_row": centers[:, 0],
                "center_col": centers[:, 1],
                "nucleus_area": 200,
                "cell_area": 900,
                "cell_contained": True,
                "pad_fraction": 0.0,
                "saturated_fraction": 0.0,
            }
        )
        meta.loc[0, "pad_fraction"] = 0.9  # left out of profiles
        crops = morphem.CropSet(meta, np.zeros((CELLS, 2, 4, 4), dtype=np.uint8))
        morphem.write_cells(
            morphem.cells_path(paths, "A_dense", image_id),
            row,
            "A_dense",
            crops,
            features.astype(np.float32),
            CHANNELS,
        )
        if image_id not in subset:
            continue
        for setting in config["apr"]["configs"]:
            noise = NOISE[f"B_{setting['id']}"]
            shifted = features + rng.normal(0, noise, size=features.shape)
            morphem.write_cells(
                morphem.cells_path(paths, f"B_{setting['id']}", image_id),
                row,
                f"B_{setting['id']}",
                crops,
                shifted.astype(np.float32),
                CHANNELS,
            )
            c_meta = meta.copy()
            c_meta["center_row"] += 1.0  # segmentation moved the nuclei a little
            c_meta = c_meta.iloc[:-1].reset_index(drop=True)  # and lost one
            c_crops = morphem.CropSet(c_meta, np.zeros((CELLS - 1, 2, 4, 4), np.uint8))
            morphem.write_cells(
                morphem.cells_path(paths, f"C_{setting['id']}", image_id),
                row,
                f"C_{setting['id']}",
                c_crops,
                shifted[:-1].astype(np.float32),
                CHANNELS,
            )


@pytest.fixture(scope="module")
def results(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Config, DataPaths, Path, dict]:
    from tests.conftest import config as config_fixture

    config = config_fixture.__wrapped__()  # ty: ignore[unresolved-attribute]
    config["apr"]["feature_wells"] = {
        "replicated_perturbations": True,
        "negative_controls": 2,
        "seed": 1,
        "sites": [1],
    }
    config["morphem"] = {
        "model_id": "CaicedoLab/MorphEm",
        "revision": "0e8d58787421f83f975634d72420d85c5dfc9c2c",
        "crop_size": 32,
        "batch_size": 4,
        "seed": 1,
        "saturation_value": 65535,
        "profile": {"max_pad_fraction": 0.25, "match_distance_px": 8},
        "decision": {
            "min_median_cell_cosine": 0.95,
            "min_median_well_profile_correlation": 0.95,
            "max_drop_percent_replicating": 10.0,
            "max_drop_median_replicate_correlation": 0.05,
            "max_drop_replicate_map": 0.05,
            "min_storage_ratio_vs_lossless_dense": 2.0,
        },
    }
    paths = DataPaths(tmp_path_factory.mktemp("manalysis") / "data")
    build_plate(paths, config, WELLS, JCPS, SITES)
    table = workflow.data.load_image_table(config, paths)
    wells_meta = workflow.reference.plate_wells(config, paths)
    subset = set(workflow.apr_feature_fields(config, table, wells_meta))
    assert subset
    _write_fields(paths, config, table, subset)
    out = tmp_path_factory.mktemp("mresults")
    pd.DataFrame(
        {
            "representation": ["apr_tol016", "apr_tol256"],
            "channel": ["all", "all"],
            "ratio_vs_lossless_dense": [1.0, 3.0],
        }
    ).to_csv(out / "storage.csv", index=False)
    tables = morphem_analysis.run_morphem_analysis(config, paths, out, workers=2)
    return config, paths, out, tables


def test_profiles_leave_out_padded_cells(
    results: tuple[Config, DataPaths, Path, dict],
) -> None:
    _, paths, out, _ = results
    coverage = pd.read_csv(out / "morphem_coverage.csv").set_index("condition")
    assert (
        coverage.loc["A_dense", "fields_done"]
        == coverage.loc["A_dense", "fields_expected"]
    )
    assert coverage.loc["A_dense", "fraction_dropped_for_padding"] == pytest.approx(
        1 / CELLS
    )
    raw = pd.read_parquet(paths.warehouse / "profiles" / "morphem_raw_A_dense.parquet")
    assert raw["Metadata_Count_Cells"].eq((CELLS - 1) * len(SITES)).all()
    assert raw["Metadata_Count_Cells_Dropped"].eq(len(SITES)).all()


def test_cell_agreement_falls_with_looser_tolerance(
    results: tuple[Config, DataPaths, Path, dict],
) -> None:
    _, _, out, _ = results
    cells = pd.read_csv(out / "morphem_cell_agreement.csv")
    everything = cells[cells["channel"] == "all"].set_index("condition")
    assert everything.loc["B_apr_tol016", "median_cosine"] > 0.99
    assert (
        everything.loc["B_apr_tol256", "median_cosine"]
        < everything.loc["B_apr_tol016", "median_cosine"]
    )
    # C loses one cell per field, so one cell of the baseline stays unmatched
    assert everything.loc["C_apr_tol016", "matched_fraction"] < 1.0
    assert set(cells["channel"]) == {"all", *CHANNELS}


def test_decision_applies_the_preset_thresholds(
    results: tuple[Config, DataPaths, Path, dict],
) -> None:
    _, _, out, _ = results
    decision = pd.read_csv(out / "morphem_decision.csv").set_index("condition")
    assert set(decision.index) == {
        "B_apr_tol016",
        "B_apr_tol256",
        "C_apr_tol016",
        "C_apr_tol256",
    }
    assert bool(decision.loc["B_apr_tol016", "pass_cell_cosine"]) is True
    assert bool(decision.loc["B_apr_tol256", "pass_cell_cosine"]) is False
    assert bool(decision.loc["B_apr_tol256", "pass_fidelity"]) is False
    assert "pass_cell_cosine" not in decision.columns or pd.isna(
        decision.loc["C_apr_tol016", "pass_cell_cosine"]
    )
    assert bool(decision.loc["B_apr_tol256", "pass_storage"]) is True
    assert bool(decision.loc["B_apr_tol016", "pass_storage"]) is False


def test_metrics_cover_baseline_and_every_condition(
    results: tuple[Config, DataPaths, Path, dict],
) -> None:
    _, _, out, _ = results
    metrics = pd.read_csv(out / "morphem_metrics.csv")
    assert {"A_dense", "A_dense_subset", "B_apr_tol016", "C_apr_tol256"} <= set(
        metrics["pipeline"]
    )
    assert (metrics["feature_set"] == "morphem_all").all()
    assert (metrics["n_features"] == len(CHANNELS) * morphem.EMBEDDING_DIM).all()


def test_embedding_is_fitted_on_the_baseline_and_applied_to_all(
    results: tuple[Config, DataPaths, Path, dict],
) -> None:
    _, _, out, tables = results
    embedding = pd.read_csv(out / "morphem_umap_embedding.csv")
    assert {"A_dense", "A_dense_subset", "B_apr_tol016"} <= set(embedding["pipeline"])
    assert embedding[["umap1", "umap2"]].notna().all().all()
    shift = embedding[embedding["pipeline"] == "B_apr_tol256"][
        "feature_displacement_from_A"
    ].mean()
    near = embedding[embedding["pipeline"] == "B_apr_tol016"][
        "feature_displacement_from_A"
    ].mean()
    assert shift > near
    assert len(tables["decision"]) == 4


def test_results_reach_the_warehouse(
    results: tuple[Config, DataPaths, Path, dict],
) -> None:
    _, paths, out, _ = results
    counts = warehouse.refresh_database(paths, out)
    assert counts["result_morphem_decision"] == 4
    assert "result_morphem_metrics" in counts
    connection = warehouse.connect(paths)
    n = connection.execute(
        "select count(*) from profile_morphem_normalized_A_dense"
    ).fetchone()
    assert n is not None
    assert n[0] == len(WELLS)
    cells = connection.execute(
        "select count(*) from morphem_cells_A_dense where well = 'A01'"
    ).fetchone()
    assert cells is not None
    assert cells[0] == CELLS * len(SITES)


def test_report_shows_the_morphem_section_and_its_own_umap(
    results: tuple[Config, DataPaths, Path, dict], tmp_path: Path
) -> None:
    import json
    import re
    import shutil

    from jump_bench import reporting

    config, paths, out, _ = results
    copied = tmp_path / "results"
    shutil.copytree(out, copied)
    (copied / "storage.csv").unlink()  # the stand-in is too thin for the storage figure
    page = reporting.build_report(
        config, paths, copied, tmp_path / "bench", tmp_path / "site", run_ids=["m"]
    )
    text = page.read_text(encoding="utf-8")
    assert "MorphEm embeddings (separate pass)" in text
    assert 'href="#morphem"' in text
    assert "Conditions" in text
    match = re.search(
        r'<script id="umap-data-morphem" type="application/json">(.*?)</script>',
        text,
        re.S,
    )
    assert match
    payload = json.loads(match.group(1).replace("<\\/", "</"))
    assert {p[1] for p in payload["points"]} >= {
        "A_dense",
        "A_dense_subset",
        "B_apr_tol016",
        "C_apr_tol256",
    }
    assert "getElementById('cv-morphem')" in text
    for name in ("morphem_cells", "morphem_replicates", "morphem_umap"):
        assert (tmp_path / "site" / "figures" / f"{name}.png").exists()
    assert (tmp_path / "site" / "data" / "morphem_decision.csv").exists()
