"""Profile comparison end to end on a small synthetic plate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jump_bench import analysis, pipeline, profiles, warehouse, workflow
from jump_bench.config import Config, DataPaths
from tests.conftest import NEGATIVE_CONTROL, build_plate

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


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, DataPaths]:
    """Eight wells, two sites: tuned, processed, with a stand-in published profile."""
    from tests.conftest import config as config_fixture

    config = config_fixture.__wrapped__()  # ty: ignore[unresolved-attribute]
    config["apr"]["feature_wells"] = {
        "replicated_perturbations": True,
        "negative_controls": 2,
        "seed": 1,
        "sites": [1],
    }
    config["decision"] = {
        "min_median_feature_pearson": 0.95,
        "min_fraction_features_pearson_0_9": 0.9,
        "max_drop_percent_replicating": 10.0,
        "max_drop_median_replicate_correlation": 0.05,
        "max_drop_replicate_map": 0.05,
        "min_storage_ratio_vs_lossless_dense": 2.0,
    }
    config["segmentation"]["tuning_fields"] = 4
    paths = DataPaths(tmp_path_factory.mktemp("plate8") / "data")
    build_plate(paths, config, WELLS, JCPS, SITES)
    workflow.tune_segmentation(config, paths, workers=1)
    table = workflow.data.load_image_table(config, paths)
    wells_meta = workflow.reference.plate_wells(config, paths)
    apr_fields = workflow.apr_feature_fields(config, table, wells_meta)
    ctx = workflow.build_context(
        config, paths, "p1", apr_fields=apr_fields, write_apr_files=False
    )
    counts = pipeline.run_fields(ctx, list(table["image_id"]), 2)
    assert counts["failed"] == 0
    # a stand-in "published" profile: the baseline plus noise, with the published naming
    raw = profiles.aggregate_condition(
        config, paths, profiles.BASELINE, list(WELLS), "mean", workers=1
    )
    rng = np.random.default_rng(0)
    columns = [c for c in raw.columns if not c.startswith("Metadata_")]
    published = raw.copy()
    published[columns] = published[columns] * (
        1 + rng.normal(0, 0.02, size=(len(raw), len(columns)))
    )
    target = paths.reference / config["reference"]["profile_parquet"]
    target.parent.mkdir(parents=True, exist_ok=True)
    published[["Metadata_Well", *columns]].assign(
        Metadata_Source="source_x", Metadata_Plate="TESTPLATE"
    ).to_parquet(target, index=False)
    pd.DataFrame(
        {
            "Metadata_Well": raw["Metadata_Well"],
            "Metadata_Count_Cells": raw["Metadata_Count_Cells"],
        }
    ).to_csv(paths.reference / config["reference"]["backend_csv"], index=False)
    return config, paths


def test_apr_feature_fields_are_a_subset_of_sites(
    plate: tuple[Config, DataPaths],
) -> None:
    config, paths = plate
    table = workflow.data.load_image_table(config, paths)
    fields = workflow.apr_feature_fields(
        config, table, workflow.reference.plate_wells(config, paths)
    )
    assert fields
    assert all(f.endswith("__s01") for f in fields)
    assert (paths.warehouse / "features" / "B_apr_tol016" / "Nuclei").exists()
    b_files = {
        p.stem
        for p in (paths.warehouse / "features" / "B_apr_tol016" / "Nuclei").glob(
            "*.parquet"
        )
    }
    assert b_files == set(fields)


def test_border_objects_are_left_out_of_profiles(
    plate: tuple[Config, DataPaths],
) -> None:
    config, paths = plate
    file = next(
        (paths.warehouse / "features" / "A_dense" / "Nuclei").glob("*A01__s01.parquet")
    )
    frame = pd.read_parquet(file)
    included = profiles.well_population(
        paths.warehouse / "features",
        "A_dense",
        "A01",
        "TESTPLATE",
        exclude_images=frozenset({file.stem.replace("A01__s01", "A01__s02")}),
    )
    everything = profiles.well_population(
        paths.warehouse / "features",
        "A_dense",
        "A01",
        "TESTPLATE",
        exclude_border=False,
        exclude_images=frozenset({file.stem.replace("A01__s01", "A01__s02")}),
    )
    assert len(everything) == len(frame)
    assert len(included) == int((~frame["touches_border"]).sum())


def test_full_analysis_writes_tables_and_decisions(
    plate: tuple[Config, DataPaths], tmp_path: Path
) -> None:
    config, paths = plate
    results = analysis.run_analysis(
        config, paths, ["p1"], tmp_path / "results", workers=1, log=lambda *_: None
    )
    for name in (
        "storage",
        "apr_fidelity_summary",
        "profile_metrics",
        "apr_decision",
        "feature_coverage",
        "umap_embedding",
        "agreement_summary",
    ):
        assert (tmp_path / "results" / f"{name}.csv").exists(), name
    metrics = results["metrics"]
    assert {"A_dense", "A_dense_subset", "D_published"} <= set(metrics["pipeline"])
    assert set(results["decision"]["condition"]) == {
        f"{p}_{c['id']}" for p in "BC" for c in config["apr"]["configs"]
    }
    embedding = results["embedding"]
    assert {"A_dense", "D_published", "B_apr_tol016"} <= set(embedding["pipeline"])
    assert embedding[["umap1", "umap2"]].notna().all().all()
    coverage = results["coverage"]
    assert set(coverage["status"]) <= {"both", "published_only", "cp_anywhere_only"}
    counts = results["table_counts"]
    assert {
        "result_apr_decision",
        "result_profile_metrics",
        "result_well_summary",
        "image_quality",
    } <= set(counts)
    connection = warehouse.connect(paths)
    rows = connection.execute("SELECT count(*) FROM result_apr_decision").fetchone()
    assert rows is not None
    assert rows[0] == len(results["decision"])
    assert (
        connection.execute(  # ty: ignore[not-subscriptable]
            "SELECT count(*) FROM profile_raw_A_dense_mean"
        ).fetchone()[0]
        > 0
    )


def test_fixed_mask_morphology_is_identical_in_condition_b(
    plate: tuple[Config, DataPaths], tmp_path: Path
) -> None:
    config, paths = plate
    results = analysis.run_analysis(
        config, paths, ["p1"], tmp_path / "results", workers=1, log=lambda *_: None
    )
    agreement = results["agreement"]["feature_agreement"]
    morphology = agreement[
        (agreement["comparison"] == "A_dense_subset vs B_apr_tol016")
        & (agreement["family"] == "Morphology (AreaShape)")
    ]
    assert len(morphology) > 20
    assert (morphology["median_relative_error"] == 0).all()


def test_consolidate_rejects_repeated_fields(plate: tuple[Config, DataPaths]) -> None:
    config, paths = plate
    with pytest.raises(ValueError, match="repeated"):
        analysis.consolidate(config, paths, ["p1", "p1"])


def test_figures_are_drawn_from_results(
    plate: tuple[Config, DataPaths], tmp_path: Path
) -> None:
    from jump_bench import figures

    config, paths = plate
    analysis.run_analysis(
        config, paths, ["p1"], tmp_path / "results", workers=1, log=lambda *_: None
    )
    drawn = figures.build_figures(
        tmp_path / "results", tmp_path / "no_benchmarks", tmp_path / "figs"
    )
    assert {
        "storage",
        "fidelity",
        "agreement_family",
        "tradeoff",
        "replicates",
        "counts",
        "stages",
        "umap",
    } <= set(drawn)
    assert all(path.stat().st_size > 2000 for path in drawn.values())


def test_report_is_a_self_contained_static_site(
    plate: tuple[Config, DataPaths], tmp_path: Path
) -> None:
    import json
    import re

    from jump_bench import reporting

    config, paths = plate
    analysis.run_analysis(
        config, paths, ["p1"], tmp_path / "results", workers=1, log=lambda *_: None
    )
    page = reporting.build_report(
        config,
        paths,
        tmp_path / "results",
        tmp_path / "bench",
        tmp_path / "site",
        run_ids=["p1"],
    )
    text = page.read_text(encoding="utf-8")
    assert "Interactive UMAP" in text
    assert "Decision on native APR feature development" in text
    match = re.search(
        r'<script id="umap-data" type="application/json">(.*?)</script>', text, re.S
    )
    assert match
    payload = json.loads(match.group(1).replace("<\\/", "</"))
    assert {p[1] for p in payload["points"]} >= {
        "A_dense",
        "D_published",
        "B_apr_tol016",
    }
    linked = [w["previews"] for w in payload["wells"].values() if w["previews"]]
    assert linked
    for record in linked:
        assert (tmp_path / "site" / record["composite"]).exists()
    assert (tmp_path / "site" / ".nojekyll").exists()
    assert (tmp_path / "site" / "data" / "apr_decision.csv").exists()


def test_sweep_scores_extra_tolerances_next_to_the_main_ones(
    plate: tuple[Config, DataPaths], tmp_path: Path
) -> None:
    from jump_bench import apr_sweep
    from jump_bench.config import with_apr_tolerances

    config, paths = plate
    results_dir = tmp_path / "results"
    analysis.run_analysis(
        config, paths, ["p1"], results_dir, workers=1, log=lambda *_: None
    )
    sweep = with_apr_tolerances(config, "64")
    table = workflow.data.load_image_table(config, paths)
    apr_fields = workflow.apr_feature_fields(
        config, table, workflow.reference.plate_wells(config, paths)
    )
    ctx = workflow.build_context(
        sweep,
        paths,
        "sweep_apr",
        apr_fields=apr_fields,
        write_apr_files=False,
        skip_independent_segmentation=True,
    )
    assert set(ctx.segmenters) == {"seg_dense"}
    counts = pipeline.run_fields(ctx, list(table["image_id"]), 1)
    assert counts["failed"] == 0
    out = apr_sweep.run_sweep_analysis(
        config, paths, "64", ["sweep_apr"], results_dir, workers=1, log=lambda *_: None
    )
    decision = out["apr_sweep_decision"]
    assert decision["condition"].tolist() == ["B_apr_tol064"]
    tradeoff = out["apr_tradeoff"]
    assert tradeoff["tolerance"].is_monotonic_increasing
    assert {"B_apr_tol016", "B_apr_tol064", "B_apr_tol256"} <= set(
        tradeoff["condition"]
    )
    assert set(tradeoff["source"]) == {"main", "sweep"}
    assert (results_dir / "apr_sweep_paired_drops.csv").exists()
    assert out["apr_sweep_storage"]["representation"].str.contains("apr_tol064").any()
