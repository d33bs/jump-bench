# jump-bench

This project tests CP-Anywhere profiling and the APR image format on one plate of JUMP Cell Painting data.

APR (Adaptive Particle Representation) stores an image as a set of particles that are large in flat areas and small near detail. The goal is to learn whether APR keeps the biology in the profiles while it saves space.

The plate is `BR00126113` from `cpg0016-jump` (source 4, batch `2021_08_23_Batch12`). It is a JUMP-Target compound plate with 384 wells, 9 fields per well and 5 channels.

## What the workflow does

1. Download the plate and its metadata. The download is pinned and checked against S3.
1. Measure image quality with CP-Anywhere and Dogscope.
1. Segment nuclei, cells and cytoplasm with CP-Anywhere AutoSegment.
1. Extract the full set of engineered features.
1. Encode each image with APR at four tolerances. Measure size and reconstruction error.
1. Repeat segmentation and features on APR images for a fixed subset of wells.
1. Build well profiles with PyCytominer. Compare them with the published CellProfiler profiles.
1. Store everything in a Parquet and DuckDB warehouse.
1. Embed nucleus crops with MorphEm in a separate GPU pass (original and APR images).
1. Write an HTML report with an interactive UMAP, benchmarks and a decision about native APR features.

The plan is in `docs/src/experiment-plan.md`. The settings are in `configs/cpg0016_plate.yaml`.

## Run it

Large files stay outside Git. Set `JUMP_BENCH_DATA_DIR` to a folder with plenty of space.

```bash
uv sync --all-groups
export JUMP_BENCH_DATA_DIR=/path/to/storage/jump-bench

scripts/stage_plate.sh                       # download the plate (44 GB)
uv run jump-bench manifest                   # check the download
uv run jump-bench tune                       # choose segmentation settings
uv run jump-bench run --run_id main_apr --well_set apr --workers 14
uv run jump-bench run --run_id main_rest --well_set rest --workers 14
uv run jump-bench analyze --run_ids main_apr,main_rest
uv run jump-bench benchmark                  # run on an idle machine
uv run jump-bench crops --wells A01,B02      # JPEG, TIFF and APR object crops
uv run jump-bench report --run_ids main_apr,main_rest
```

Each `run` can restart. It skips fields that finished.

### Run it again and compare

To repeat the plate with a newer CP-Anywhere, make a second data root that keeps the downloaded images and the tuned segmenters, then compare the two runs.

```bash
scripts/new_data_root.sh /path/to/jump-bench /path/to/jump-bench-v2
export JUMP_BENCH_DATA_DIR=/path/to/jump-bench-v2 JUMP_BENCH_SHARED_DIR=/path/to/jump-bench
# run, then:
PREVIOUS_ROOT=/path/to/jump-bench PREVIOUS_LABEL="cp-anywhere 0.0.9" scripts/finalize.sh
```

`jump-bench compare_runs` compares stage times, profile metrics, APR verdicts and the feature values of a random sample of fields. The report gets a comparison section.

### Add a second plate

A second plate uses its own config file and its own data root. The settings and the decision thresholds stay the same, so the two plates can be compared.

```bash
export JUMP_BENCH_CONFIG=configs/cpg0016_plate2.yaml JUMP_BENCH_DATA_DIR=/path/to/jump-bench-plate2
SOURCE=source_4 BATCH=2021_08_30_Batch13 PLATE=BR00127145 \
  MEAS=BR00127145__2021-09-22T04_01_46-Measurement1 scripts/stage_plate.sh
# then: manifest, tune, run, analyze, as above
OTHER_ROOT=/path/to/jump-bench OTHER_PLATE=BR00126113 scripts/finalize_morphem.sh
```

`scripts/rerun.sh` runs these steps one by one (`stage`, `prepare`, `main`, `sweep`, `finalize`, `morphem`, `final`). `jump-bench compare_plates` sets the APR verdicts, profile metrics, cell counts and agreement with the published profiles of the two plates side by side. The report gets a "Second plate" section.

### MorphEm pass (needs a GPU)

MorphEm is a learned model. It is kept apart from the engineered features, and it does not change the APR decision.
torch is not a project dependency, so the pass uses its own environment.

```bash
scripts/morphem_env.sh                       # separate environment with torch
uv run jump-bench morphem_download           # pinned model, stored under the data folder
scripts/run_morphem.sh                       # embeds every field; retries and skips finished fields
uv run jump-bench morphem_analyze            # profiles, metrics, decision, UMAP, warehouse tables
uv run jump-bench report --run_ids main_apr,main_rest
```

Use `--wells A01,B02` and `--limit 10` with `jump-bench morphem` for a small trial. See `docs/src/morphem.md`.

### Time against traditional CellProfiler (Linux, container)

This step runs the pipeline the JUMP consortium used (`JUMP_analysis_v3.cppipe`) on a few fields. It uses CellProfiler 4.2.8 in an Apptainer container. Use it to compare time and results with CP-Anywhere. It needs Linux, because Apptainer does not run on macOS. Use `--runtime docker` elsewhere.

```bash
scripts/cellprofiler_env.sh                  # installs Apptainer from conda-forge (no root) and builds the image
uv run jump-bench cellprofiler --run_id cp_sample --wells C01,G01,K01,O01 --workers 14
uv run jump-bench cellprofiler_compare --run_id cp_sample
```

Each field gets its own container run, as in the published analysis. The pipeline file is not stored in this repository because its source repository has no license. It is downloaded from a pinned commit and checked against a SHA-256. The command also downloads the brightfield images of the chosen fields, because this pipeline measures them. The run writes `fields.csv` (time, CPU and peak memory per field), `modules.csv` (time per module), `published_agreement.csv` (objects and columns compared with the published per-site outputs) and `timing_comparison.csv`.

## Results

The report is the `report/` page of the project documentation site. The warehouse is a DuckDB file and Parquet tables in `$JUMP_BENCH_DATA_DIR/warehouse`.

## Develop

```bash
uv run --frozen pytest
pre-commit run --all-files
```
