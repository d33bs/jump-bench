"""Command line interface for jump-bench."""

from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from pathlib import Path

import fire
import pandas as pd

from jump_bench import (
    analysis,
    apr_sweep,
    benchmarks,
    cellprofiler_run,
    crops,
    data,
    morphem,
    morphem_analysis,
    pipeline,
    plate_comparison,
    profiles,
    reference,
    run_comparison,
    warehouse,
    workflow,
)
from jump_bench.config import Config, DataPaths, load_config, with_apr_tolerances

REPO_ROOT = Path(__file__).resolve().parents[2]
_COMPARED = ("stage_summary", "profile_metrics", "apr_decision")


def _prepare(
    config_path: str | None,
    data_dir: str | None,
    apr_tolerances: str | tuple[int, ...] | int | None = None,
) -> tuple[Config, DataPaths]:
    config = load_config(config_path)
    if apr_tolerances:
        config = with_apr_tolerances(config, apr_tolerances)
    paths = DataPaths.from_env(data_dir)
    paths.ensure()
    return config, paths


class JumpBenchCLI:
    """Steps of the single-plate JUMP benchmark. Run them in order."""

    def metadata(self, config: str | None = None, data_dir: str | None = None) -> None:
        """Download the pinned JUMP and JUMP-Target metadata files."""
        _, paths = _prepare(config, data_dir)
        frame = reference.fetch_metadata(paths)
        frame.to_csv(paths.manifests / "metadata_files.csv", index=False)
        print(frame.to_string())

    def manifest(
        self, config: str | None = None, data_dir: str | None = None, workers: int = 8
    ) -> None:
        """Fetch pinned metadata and verify the downloaded plate against S3.

        Writes ``manifests/source_manifest.parquet`` and a JSON summary.
        """
        cfg, paths = _prepare(config, data_dir)
        print(reference.fetch_metadata(paths).to_string())
        table = data.load_image_table(cfg, paths)
        expected = len(table) * len(cfg["dataset"]["channels"])
        start = time.perf_counter()
        manifest = data.build_source_manifest(cfg, paths, table, workers=workers)
        summary = data.summarize_manifest(manifest, expected)
        summary["seconds"] = time.perf_counter() - start
        manifest.to_parquet(paths.manifests / "source_manifest.parquet", index=False)
        (paths.manifests / "source_manifest_summary.json").write_text(
            json.dumps(summary, indent=2, default=str)
        )
        print(json.dumps(summary, indent=2, default=str))

    def tune(
        self, config: str | None = None, data_dir: str | None = None, workers: int = 4
    ) -> None:
        """Tune automatic segmentation for the dense and each APR representation."""
        cfg, paths = _prepare(config, data_dir)
        print(workflow.tune_segmentation(cfg, paths, workers=workers).to_string())

    def run(
        self,
        run_id: str,
        config: str | None = None,
        data_dir: str | None = None,
        limit: int | None = None,
        wells: str | tuple[str, ...] | None = None,
        workers: int = 8,
        output_root: str | None = None,
        well_set: str = "all",
        reverse: bool = False,
        skip_features: bool = False,
        skip_apr_features: bool = False,
        skip_independent_segmentation: bool = False,
        write_previews: bool = True,
        write_apr_files: bool = True,
        apr_tolerances: str | tuple[int, ...] | int | None = None,
    ) -> None:
        """Process fields (restartable).

        ``wells`` is a comma-separated list, e.g. ``A01,B02``. ``well_set`` is
        ``all``, ``apr`` (wells that also get APR-condition features at the
        configured sites) or ``rest`` (every other well, baseline features only).
        ``apr_tolerances`` (for example ``128,192``) replaces the configured APR
        settings, for exploratory sweeps; combine it with
        ``skip_independent_segmentation`` because no segmenter is tuned for them.
        """
        cfg, paths = _prepare(config, data_dir, apr_tolerances)
        table = data.load_image_table(cfg, paths)
        wells_meta = reference.plate_wells(cfg, paths)
        apr_wells = set(workflow.select_apr_feature_wells(cfg, wells_meta))
        if well_set != "all":
            inside = table["well"].isin(apr_wells)
            table = table[inside] if well_set == "apr" else table[~inside]
        apr_fields = workflow.apr_feature_fields(
            cfg, data.load_image_table(cfg, paths), wells_meta
        )
        if wells:
            # fire turns "A01,B02" into a tuple, so accept both forms
            selected = (
                wells.split(",") if isinstance(wells, str) else [str(w) for w in wells]
            )
            table = table[table["well"].isin(selected)]
        image_ids = list(table["image_id"])
        if reverse:
            # lets a second run work from the other end of the same queue
            image_ids = image_ids[::-1]
        image_ids = image_ids[: limit or None]
        ctx = workflow.build_context(
            cfg,
            paths,
            run_id,
            Path(output_root) if output_root else None,
            apr_fields=apr_fields,
            skip_features=skip_features,
            skip_apr_features=skip_apr_features or well_set == "rest",
            write_previews=write_previews,
            write_apr_files=write_apr_files,
            skip_independent_segmentation=skip_independent_segmentation,
        )
        run_dir = ctx.output_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        record = workflow.experiment_record(
            cfg, run_id, REPO_ROOT, {"workers": workers, "fields": len(image_ids)}
        )
        (run_dir / "experiment.json").write_text(json.dumps(record, indent=2))
        counts = pipeline.run_fields(
            ctx, image_ids, workers, log=run_dir / "progress.log"
        )
        print(json.dumps(counts))

    def analyze(
        self,
        run_ids: str | tuple[str, ...],
        config: str | None = None,
        data_dir: str | None = None,
        workers: int = 8,
        results_dir: str | None = None,
    ) -> None:
        """Consolidate run records, build profiles, metrics and embeddings.

        ``run_ids`` is a comma-separated list such as ``main_apr,main_rest``.
        """
        cfg, paths = _prepare(config, data_dir)
        ids = (
            run_ids.split(",")
            if isinstance(run_ids, str)
            else [str(r) for r in run_ids]
        )
        results = Path(results_dir) if results_dir else paths.reports / "results"
        analysis.run_analysis(cfg, paths, ids, results, workers=workers)
        print(f"results in {results}")

    def benchmark(
        self,
        kind: str = "all",
        config: str | None = None,
        data_dir: str | None = None,
        scratch: str | None = None,
    ) -> None:
        """Run performance benchmarks on a fixed subset of fields.

        ``kind`` is ``storage``, ``representations``, ``scaling``, ``image_size``,
        ``overhead`` or ``all``.
        Run on an otherwise idle machine; results go to ``<data_dir>/benchmarks``.
        """
        cfg, paths = _prepare(config, data_dir)
        settings = cfg["benchmarks"]
        scratch_dir = Path(scratch or tempfile.mkdtemp(prefix="jump-bench-scratch-"))
        scratch_dir.mkdir(parents=True, exist_ok=True)
        count, repeats = int(settings["subset_fields"]), int(settings["repeats"])
        kinds = (
            ["storage", "representations", "scaling", "image_size", "overhead"]
            if kind == "all"
            else [kind]
        )
        for name in kinds:
            start = time.perf_counter()
            if name == "storage":
                frame = benchmarks.storage_access(
                    cfg, paths, scratch_dir, count, repeats
                )
            elif name == "representations":
                frame = benchmarks.representation_costs(cfg, paths, count, repeats)
            elif name == "scaling":
                frame = benchmarks.worker_scaling(
                    cfg,
                    paths,
                    scratch_dir,
                    int(settings["scaling_fields"]),
                    list(settings["worker_counts"]),
                    repeats,
                )
            elif name == "image_size":
                frame = benchmarks.image_size_scaling(
                    cfg,
                    paths,
                    list(settings["image_sizes"]),
                    int(settings["image_size_fields"]),
                    repeats,
                )
            elif name == "overhead":
                frame = pd.DataFrame([benchmarks.instrumentation_overhead()])
            else:
                raise ValueError(f"unknown benchmark kind: {name}")
            frame["hostname"] = platform.node()
            frame.to_csv(paths.benchmarks / f"{name}.csv", index=False)
            print(f"{name}: {len(frame)} rows in {time.perf_counter() - start:.0f}s")
        (paths.benchmarks / "environment.json").write_text(
            json.dumps(
                {
                    "hardware": workflow.hardware_description(),
                    "software": workflow.software_versions(),
                },
                indent=2,
            )
        )

    def crops(
        self,
        wells: str | tuple[str, ...] = "auto",
        config: str | None = None,
        data_dir: str | None = None,
    ) -> None:
        """Export object crops (JPEG, TIFF, APR) for every field of some wells.

        ``wells`` is a comma-separated list, or ``auto`` for one negative-control
        well and one well of a replicated compound.
        """
        cfg, paths = _prepare(config, data_dir)
        table = data.load_image_table(cfg, paths)
        if wells == "auto":
            meta = reference.plate_wells(cfg, paths)
            control = cfg["dataset"]["negative_control_jcp"]
            replicated = meta[(meta["n_replicates"] > 1) & (meta["jcp2022"] != control)]
            selected = [
                sorted(meta.loc[meta["jcp2022"] == control, "well"])[0],
                sorted(replicated["well"])[0],
            ]
        else:
            selected = (
                wells.split(",") if isinstance(wells, str) else [str(w) for w in wells]
            )
        ids = list(table[table["well"].isin(selected)]["image_id"])
        out_dir = paths.warehouse / "crops"
        timings, index = crops.export_crops(cfg, paths, ids, out_dir)
        tables = paths.warehouse / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        timings.to_parquet(tables / "crop_timings.parquet", index=False)
        index.to_parquet(tables / "object_artifacts.parquet", index=False)
        print(f"wells {selected}: {len(ids)} fields, {len(index)} crops")

    def morphem_download(
        self, config: str | None = None, data_dir: str | None = None
    ) -> None:
        """Download the pinned MorphEm model into ``<data_dir>/models/morphem``."""
        cfg, paths = _prepare(config, data_dir)
        print(f"model files in {morphem.download_model(cfg, paths)}")

    def morphem(
        self,
        config: str | None = None,
        data_dir: str | None = None,
        wells: str | tuple[str, ...] | None = None,
        limit: int | None = None,
        include: str = "A,B,C",
        prefetch: int = 3,
        device: str = "cuda",
    ) -> None:
        """Embed nucleus-centered crops with MorphEm (a separate pass, needs a GPU).

        ``include`` picks conditions: ``A`` (baseline, every field), ``B`` and ``C``
        (APR conditions, subset fields only). ``wells`` and ``limit`` make a small
        pilot. Finished fields are skipped, so the command can be run again.
        """
        cfg, paths = _prepare(config, data_dir)
        selected = (
            None
            if wells is None
            else wells.split(",")
            if isinstance(wells, str)
            else [str(w) for w in wells]
        )
        table = data.load_image_table(cfg, paths)
        apr_fields = workflow.apr_feature_fields(
            cfg, table, reference.plate_wells(cfg, paths)
        )
        work = morphem.pending_work(
            cfg,
            paths,
            table,
            apr_fields,
            selected,
            limit,
            tuple(include.replace(" ", "").split(",")),
        )
        settings = cfg["morphem"]
        embedder = morphem.Embedder.load(
            morphem.model_directory(paths),
            int(settings["batch_size"]),
            int(settings["seed"]),
            device,
        )
        folder = morphem.morphem_dir(paths)
        folder.mkdir(parents=True, exist_ok=True)
        record = morphem.experiment_record(
            cfg, embedder, morphem.model_directory(paths), REPO_ROOT
        )
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        (folder / f"experiment_{stamp}.json").write_text(
            json.dumps({**record, "fields_to_do": len(work)}, indent=2, default=str)
        )
        print(f"{len(work)} fields to embed")
        result = morphem.run_pass(cfg, paths, embedder, work, prefetch=prefetch)
        print(json.dumps(result, indent=2))
        if result["failed"]:
            raise SystemExit(f"{result['failed']} fields failed; see morphem/failures")

    def morphem_analyze(
        self,
        config: str | None = None,
        data_dir: str | None = None,
        workers: int = 8,
        results_dir: str | None = None,
    ) -> None:
        """Profiles, agreement, metrics, decision and UMAP for the MorphEm pass.

        Writes ``morphem_*`` tables next to the other results and refreshes the
        DuckDB warehouse.
        """
        cfg, paths = _prepare(config, data_dir)
        results = Path(results_dir) if results_dir else paths.reports / "results"
        morphem_analysis.run_morphem_analysis(cfg, paths, results, workers=workers)
        counts = warehouse.refresh_database(paths, results)
        print(f"results in {results}; warehouse tables: {len(counts)}")

    def apr_sweep_analyze(
        self,
        tolerances: str | tuple[int, ...] | int,
        run_ids: str | tuple[str, ...],
        config: str | None = None,
        data_dir: str | None = None,
        workers: int = 8,
        results_dir: str | None = None,
    ) -> None:
        """Score extra APR tolerances (condition B) against the baseline.

        Run ``jump-bench analyze`` first. ``run_ids`` are the sweep runs made with
        ``jump-bench run --apr_tolerances ...``.
        """
        cfg, paths = _prepare(config, data_dir)
        ids = (
            run_ids.split(",")
            if isinstance(run_ids, str)
            else [str(r) for r in run_ids]
        )
        results = Path(results_dir) if results_dir else paths.reports / "results"
        out = apr_sweep.run_sweep_analysis(
            cfg, paths, tolerances, ids, results, workers=workers
        )
        print(out["apr_tradeoff"].to_string(index=False))

    def compare_runs(
        self,
        previous_root: str,
        previous_results: str | None = None,
        label: str = "previous run",
        sample: int = 200,
        config: str | None = None,
        data_dir: str | None = None,
        results_dir: str | None = None,
    ) -> None:
        """Compare this run with an earlier run of the same plate.

        Reads the earlier run's result tables and the feature files of a seeded
        sample of fields, and writes ``run_comparison_*`` tables next to this
        run's results. The report picks them up.
        """
        cfg, paths = _prepare(config, data_dir)
        old = DataPaths.from_env(previous_root)
        old_results = (
            Path(previous_results) if previous_results else old.reports / "results"
        )
        new_results = Path(results_dir) if results_dir else paths.reports / "results"
        out = new_results
        previous = {n: pd.read_csv(old_results / f"{n}.csv") for n in _COMPARED}
        current = {n: pd.read_csv(new_results / f"{n}.csv") for n in _COMPARED}
        run_comparison.compare_stage_times(
            previous["stage_summary"], current["stage_summary"]
        ).to_csv(out / "run_comparison_stage_times.csv", index=False)
        run_comparison.compare_metrics(
            previous["profile_metrics"], current["profile_metrics"]
        ).to_csv(out / "run_comparison_metrics.csv", index=False)
        run_comparison.compare_decisions(
            previous["apr_decision"], current["apr_decision"]
        ).to_csv(out / "run_comparison_decisions.csv", index=False)
        ids = run_comparison.sample_image_ids(
            old.warehouse, sample, int(cfg["umap"]["seed"])
        )
        conditions = [
            c
            for c in profiles.condition_ids(cfg)
            if (paths.warehouse / "features" / c).exists()
        ]
        differences = run_comparison.feature_differences(
            old.warehouse, paths.warehouse, ids, conditions
        )
        run_comparison.summarize_feature_differences(differences).to_csv(
            out / "run_comparison_features.csv", index=False
        )
        differences[~differences["identical"]].to_csv(
            out / "run_comparison_feature_differences.csv", index=False
        )
        pd.DataFrame(
            [
                {
                    "label": label,
                    "previous_root": str(old.root),
                    "fields_compared": len(ids),
                }
            ]
        ).to_csv(out / "run_comparison_info.csv", index=False)
        print(f"wrote run_comparison_* to {out} ({len(ids)} fields, label: {label})")

    def compare_plates(
        self,
        other_root: str,
        other_plate: str,
        other_results: str | None = None,
        config: str | None = None,
        data_dir: str | None = None,
        results_dir: str | None = None,
    ) -> None:
        """Compare this plate's results with those of another plate.

        ``other_root`` is the other plate's data root and ``other_plate`` its plate
        name. Writes ``plate_comparison_*`` tables next to this plate's results;
        the report picks them up. Run ``analyze`` for both plates first.
        """
        cfg, paths = _prepare(config, data_dir)
        other = DataPaths.from_env(other_root)
        theirs = Path(other_results) if other_results else other.reports / "results"
        mine = Path(results_dir) if results_dir else paths.reports / "results"
        names = plate_comparison.COMPARED
        tables = plate_comparison.compare_tables(
            plate_comparison.read_results(theirs, names),
            plate_comparison.read_results(mine, names),
        )
        for name, frame in tables.items():
            frame.to_csv(mine / f"{name}.csv", index=False)
        plate_comparison.info_table(
            (other_plate, plate_comparison.recorded_batch(other.warehouse)),
            (cfg["dataset"]["plate"], cfg["dataset"]["batch"]),
        ).to_csv(mine / "plate_comparison_info.csv", index=False)
        print(f"wrote {len(tables)} plate_comparison_* tables to {mine}")

    def cellprofiler(
        self,
        run_id: str,
        wells: str | tuple[str, ...] | None = None,
        n_wells: int = 4,
        sites: str | tuple[int, ...] | int | None = None,
        workers: int = 8,
        runtime: str = "apptainer",
        image: str | None = None,
        timeout: int = 7200,
        config: str | None = None,
        data_dir: str | None = None,
    ) -> None:
        """Run the published JUMP CellProfiler pipeline on a few fields, in a container.

        This gives the traditional-CellProfiler time and outputs to compare with
        cp-anywhere. Linux only for ``apptainer`` (build the image with
        ``scripts/cellprofiler_env.sh``). Restartable: finished fields are skipped.
        ``wells`` is a comma-separated list; without it, ``n_wells`` wells are spread
        over the plate. ``sites`` defaults to every site of each well. ``image`` is the
        ``.sif`` path (apptainer) or image tag (docker); the default is
        ``$JUMP_BENCH_CP_SIF`` or ``~/jump-bench-scratch/cellprofiler.sif``.
        """
        if runtime not in ("apptainer", "docker"):
            raise ValueError(f"runtime must be apptainer or docker, got {runtime}")
        if runtime == "apptainer" and platform.system() != "Linux":
            raise RuntimeError("apptainer runs only on Linux; use runtime=docker here")
        cfg, paths = _prepare(config, data_dir)
        dataset = cfg["dataset"]
        table = pd.read_csv(paths.reference / cfg["reference"]["load_data_csv"])
        table = table[table["Metadata_Plate"] == dataset["plate"]]
        fields = cellprofiler_run.choose_fields(
            table, wells, n_wells, sites, dataset["sites_per_well"]
        )
        prefix = dataset["prefix"]
        chosen_rows = cellprofiler_run.load_data_for_fields(
            table, fields, prefix, paths.raw
        )
        needed = cellprofiler_run.missing_inputs(chosen_rows, prefix, paths.raw)
        print(f"{len(fields)} fields; downloading {len(needed)} files")
        cellprofiler_run.download_inputs(needed, paths.raw)
        run_dir = paths.root / "cellprofiler" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        pipeline_text = cellprofiler_run.fetch_pipeline(
            paths.root / "cellprofiler" / cellprofiler_run.PIPELINE_NAME
        )
        sif = image or os.environ.get("JUMP_BENCH_CP_SIF")
        if runtime == "apptainer":
            sif = sif or str(Path.home() / "jump-bench-scratch" / "cellprofiler.sif")
        else:
            sif = (
                sif
                or f"cellprofiler/cellprofiler:{cellprofiler_run.CELLPROFILER_VERSION}"
            )
        raw = paths.raw.resolve()

        def build(in_dir: Path, pipeline: Path, out_dir: Path) -> list[str]:
            return cellprofiler_run.container_command(
                sif,
                pipeline,
                in_dir,
                out_dir,
                read_only=(raw,),
                runtime=runtime,
            )

        cellprofiler_run.write_run_record(
            run_dir,
            {
                "run_id": run_id,
                "cellprofiler": cellprofiler_run.CELLPROFILER_VERSION,
                "pipeline": cellprofiler_run.PIPELINE_NAME,
                "pipeline_commit": cellprofiler_run.PIPELINE_COMMIT,
                "pipeline_sha256": cellprofiler_run.PIPELINE_SHA256,
                "runtime": runtime,
                "image": str(sif),
                "image_sha256": cellprofiler_run.sha256_or_none(Path(sif)),
                "workers": workers,
                "fields": fields,
                "host": platform.node(),
                "system": platform.platform(),
                "logical_cpus": os.cpu_count(),
            },
        )
        start = time.perf_counter()
        results = cellprofiler_run.run_fields(
            run_dir,
            fields,
            table,
            prefix,
            paths.raw,
            pipeline_text,
            build,
            workers=workers,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - start
        failed = results[results["returncode"] != 0]
        print(f"{len(results)} fields, {len(failed)} failed, {elapsed:.0f} s elapsed")
        if len(failed) == len(results):
            raise RuntimeError(
                f"every field failed; see {run_dir}/fields/*/cellprofiler.log"
            )
        fields_table, modules = cellprofiler_run.summarize_run(run_dir)
        print(modules.sort_values("total_wall_s", ascending=False).head(8).to_string())
        print(fields_table[["wall_s", "cpu_s", "max_rss_bytes"]].describe().to_string())
        analysis_prefix = (
            f"{dataset['source']}/workspace/analysis/{dataset['batch']}/"
            f"{dataset['plate']}/analysis"
        )
        agreement = cellprofiler_run.compare_with_published(
            run_dir, dataset["plate"], analysis_prefix
        )
        print(agreement.groupby("table")[["objects_ours", "objects_published"]].sum())

    def cellprofiler_compare(
        self,
        run_id: str,
        anywhere_root: str | None = None,
        anywhere_runs: str = "main_*",
        config: str | None = None,
        data_dir: str | None = None,
    ) -> None:
        """Set a ``cellprofiler`` run's per-field time beside cp-anywhere's.

        Reads the cp-anywhere records of the same fields (runs matching
        ``anywhere_runs``) from the warehouse of ``anywhere_root``, which defaults
        to this data root, and writes ``timing_comparison.csv`` into the run folder.
        """
        _, paths = _prepare(config, data_dir)
        run_dir = paths.root / "cellprofiler" / run_id
        fields = pd.read_csv(run_dir / "fields.csv")
        warehouse = DataPaths.from_env(anywhere_root or paths.root).warehouse
        other = cellprofiler_run.cp_anywhere_times(
            warehouse, fields["image_id"], anywhere_runs
        )
        table = cellprofiler_run.timing_comparison(fields, other)
        table.to_csv(run_dir / "timing_comparison.csv", index=False)
        print(table.to_string(index=False))
        print(table[["cpu_ratio", "wall_ratio"]].describe().to_string())

    def compare_morphem_runs(
        self,
        previous_root: str,
        sample: int = 100,
        config: str | None = None,
        data_dir: str | None = None,
        results_dir: str | None = None,
    ) -> None:
        """Compare MorphEm embeddings of sampled fields with an earlier run."""
        cfg, paths = _prepare(config, data_dir)
        old = DataPaths.from_env(previous_root)
        out = Path(results_dir) if results_dir else paths.reports / "results"
        ids = run_comparison.sample_image_ids(
            old.warehouse, sample, int(cfg["umap"]["seed"])
        )
        conditions = [
            "A_dense",
            *[c for c in profiles.condition_ids(cfg) if c[0] in "BC"],
        ]
        table = run_comparison.morphem_differences(old, paths, ids, conditions)
        table.to_csv(out / "run_comparison_morphem.csv", index=False)
        print(table.to_string(index=False))

    def report(
        self,
        run_ids: str | tuple[str, ...],
        config: str | None = None,
        data_dir: str | None = None,
        out: str = "docs/extra/report",
        results_dir: str | None = None,
    ) -> None:
        """Write the static HTML report (GitHub Pages ready) from analysis results."""
        from jump_bench import (
            reporting,
        )  # imported here so other commands do not need matplotlib

        cfg, paths = _prepare(config, data_dir)
        ids = (
            run_ids.split(",")
            if isinstance(run_ids, str)
            else [str(r) for r in run_ids]
        )
        page = reporting.build_report(
            cfg,
            paths,
            Path(results_dir) if results_dir else paths.reports / "results",
            paths.benchmarks,
            Path(out),
            run_ids=ids,
        )
        print(f"report: {page}")

    def warehouse(self, config: str | None = None, data_dir: str | None = None) -> None:
        """Rebuild the DuckDB warehouse from Parquet tables, results and benchmarks."""
        _, paths = _prepare(config, data_dir)
        counts = warehouse.refresh_database(paths)
        print(json.dumps(counts, indent=2))

    def summary(self, config: str | None = None, data_dir: str | None = None) -> None:
        """Print the image table size and plate metadata coverage."""
        cfg, paths = _prepare(config, data_dir)
        table = data.load_image_table(cfg, paths)
        wells = reference.plate_wells(cfg, paths)
        print(
            pd.Series(
                {
                    "fields": len(table),
                    "wells": table["well"].nunique(),
                    "annotated_wells": len(wells),
                }
            )
        )


def trigger() -> None:
    """Run the command line interface."""
    fire.Fire(JumpBenchCLI)
