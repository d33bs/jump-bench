# JUMP: CP-Anywhere Profiling and APR Evaluation

## Repository setup and reproducibility

- Repository name: `jump-bench`.
- Description: Benchmarking image quality, segmentation, morphology profiling, and APR representations with CP-Anywhere on JUMP Cell Painting data.
- Generate the repository using the [CU-DBMI Python research software template](https://github.com/CU-DBMI/template-uv-python-research-software) through Copier, rather than forking the template.
- Select `use_rust=false` and `formal_verification=none` initially. Keep native algorithms in upstream libraries. Use `jump_bench` as the Python package name.

```bash
uvx copier copy --vcs-ref=HEAD \
  https://github.com/CU-DBMI/template-uv-python-research-software \
  jump-bench
cd jump-bench
git init
uv sync
uv run pytest
```

Record the exact template revision and retain Copier answers for reproducibility. Supply the actual repository URL, author metadata, and reviewer during generation. Check the generated configuration before committing it.

### Proposed layout

```text
jump-bench/
├── src/jump_bench/
│   ├── data.py
│   ├── quality.py
│   ├── segmentation.py
│   ├── apr.py
│   ├── features.py
│   ├── warehouse.py
│   ├── benchmarks.py
│   └── reporting.py
├── configs/cpg0016_plate.yaml
├── notebooks/
├── reports/
├── tests/
└── docs/experiment-plan.md
```

- Use `uv` and commit the dependency lockfile. Record exact upstream package versions or Git revisions for each run.
- Retain template linting, pre-commit checks, pytest, coverage, and GitHub Actions. Test with small fixtures in CI, not the full plate. Verify coverage targets the benchmark package.
- Test stable object identities, warehouse joins, APR round-trip comparisons, and restart behavior. Keep full-plate execution separate from CI.
- Disable PyPI publishing initially. Use the template documentation deployment to publish compact benchmark summaries, UMAP visualizations, and representative image previews through GitHub Pages, subject to data licensing and size limits.
- Keep large images, masks, APR objects, warehouse files, and full measurement tables outside Git. Commit manifests, configurations, code, and small test fixtures. Record artifact locations and checksums.
- Keep orchestration in this repository; contribute reusable scientific algorithms and fixes upstream to CP-Anywhere, Dogscope, and other relevant libraries.

## 1. Objectives

Use CP-Anywhere to process one production JUMP plate (`cpg0016-jump`) and establish a reproducible benchmark for microscopy profiling.

- Evaluate automatic segmentation and full engineered feature extraction.
- Gather whole-image quality metrics using Dogscope and available CP-Anywhere quality functions.
- Build a reusable warehouse of image objects, masks, measurements, profiles, and benchmarks.
- Determine whether Adaptive Particle Representation (APR) preserves biological information while reducing representation size.
- Compare CP-Anywhere profiles with published CellProfiler profiles where matching data are available.
- Determine whether further APR-native feature development is justified.

## 2. Dataset and execution

Select exactly one 384-well production plate from `cpg0016-jump`, preferably a JUMP-MOA plate with within-plate replicates, controls, and matching published CellProfiler profiles. Verify the plate identifier and source manifest before execution. Run a small subset of wells as a smoke test, then process every available well, field, and fluorescence channel on the selected plate. Do not expand to additional plates in this experiment. Reserve an initial target of 1 TB on Isilon, subject to quota and measured input and output sizes during the smoke test.

Record dataset versions, image channels, plate and well identifiers, fields of view, perturbations, source checksums, software versions, hardware, and processing configuration. Verify the availability and identity of matching published CellProfiler profiles before running comparisons.

Use CP-Anywhere as the primary processing engine. Use Dogscope for whole-image quality measurements and PyCytominer for downstream profile processing. Use DuckDB to query the warehouse and produce reporting tables.

### 2.1 Isilon storage and data staging

Use `/mnt/bandicoot/jump-bench` as the default persistent storage root. Allow an environment variable to override this path for other execution environments.

```bash
export JUMP_BENCH_DATA_DIR=/mnt/bandicoot/jump-bench
```

```text
/mnt/bandicoot/jump-bench/
├── raw/
├── reference/
├── warehouse/
│   ├── jpeg/
│   ├── apr/
│   ├── masks/
│   └── features/
├── cache/
├── manifests/
├── benchmarks/
└── reports/
```

Verify the Isilon mount, write permissions, available quota, and plate size before downloading. Download the selected plate directly from JUMP S3 to Isilon once, using resumable transfers. Preserve the original files without modification. Record source object keys, sizes, available checksums, and locally computed checksums in the manifest. Validate completeness before processing.

Keep all persistent scientific artifacts and benchmark outputs on Isilon. Keep the repository separate from the data root. Use run-specific output paths to avoid overwriting results. Local SSD scratch is optional for temporary processing and controlled performance comparisons; copy required outputs back to Isilon before cleanup.

## 3. Processing workflow

```mermaid
flowchart TD
    A[JUMP source images] --> B[Whole-image quality metrics: Dogscope and CP-Anywhere]
    A --> C[CP-Anywhere automatic segmentation]
    A --> D[APR conversion at multiple settings]
    A --> E[JPEG image objects]
    C --> F[Segmentation masks and object identities]
    F --> G[Full engineered features on original images]
    A --> G
    D --> H[Dense APR reconstruction]
    H --> I[Full engineered features on reconstructed images]
    F --> I
    H --> J[Optional independent automatic segmentation]
    B --> K[Warehouse]
    D --> K
    E --> K
    F --> K
    G --> K
    I --> K
    J --> K
    K --> L[PyCytominer profiles]
    M[Published CellProfiler profiles] --> N[Comparative evaluation]
    L --> N
    N --> O[UMAP and benchmark report]
```

### 3.1 Whole-image quality assessment

- Run all applicable Dogscope quality measurements on each source image and channel.
- Collect available CP-Anywhere image quality measurements, including intensity, saturation, focus, noise, and illumination statistics where supported.
- Record quality measurements on APR-reconstructed images using the same settings.
- Collect APR particle counts, resolution distributions, and represented area by resolution level where exposed by the existing integration.
- Retain raw quality measurements, quality flags, and any quality decision separately. Do not silently exclude images; report exclusions and their effects.

### 3.2 Automatic segmentation

- Use CP-Anywhere automatic segmentation to select supported algorithms and parameters for nuclei, cells, and cytoplasm where applicable.
- Record selected algorithms, parameters, model versions, decision scores when available, runtime, and failures.
- Store masks and stable object identifiers.
- Record object counts, sizes, boundary contact, and other available segmentation quality measurements.
- Review a stratified sample of segmentation overlays. Do not treat agreement with another automated pipeline as ground truth.

### 3.3 Image and object storage

Store JPEG and APR objects in the warehouse or in associated object storage referenced by warehouse tables.

- Store full-field JPEG previews and object-level JPEG crops for inspection and reporting.
- Store full-field APR representations and, where supported, corresponding APR object crops. If native APR cropping is unavailable, record the cost of creating APR from dense crops separately.
- Store lossless masks and references to original scientific images.
- Preserve channel identity, crop coordinates, image dimensions, intensity scaling, JPEG quality, APR parameters, and checksums.
- Use JPEG only for visualization. Do not use lossy JPEG images as inputs to scientific feature extraction.
- Record full-field and crop storage costs separately, including duplicated data and metadata overhead.

### 3.4 Full engineered feature extraction

Run all applicable implemented CP-Anywhere engineered feature families, including intensity, morphology, texture, granularity, radial distribution, and spatial or neighborhood measurements where supported.

Capture the feature inventory and compare it with the CellProfiler reference inventory. Report unsupported features, missing values, and failed measurements rather than assuming full CellProfiler parity.

Use original scientific images and lossless segmentation masks. Preserve single-object measurements and image-level measurements before aggregation.

## 4. APR experiment

Run the following paired conditions on matching images and channels.

| Condition             | Image representation          | Segmentation                       | Feature extraction              |
| --------------------- | ----------------------------- | ---------------------------------- | ------------------------------- |
| A: Baseline           | Original dense image          | Automatic segmentation             | Dense CP-Anywhere               |
| B: APR fidelity       | APR-reconstructed dense image | Reuse A masks                      | Dense CP-Anywhere               |
| C: APR workflow       | APR-reconstructed dense image | Independent automatic segmentation | Dense CP-Anywhere               |
| D: External reference | Published JUMP data           | Published CellProfiler workflow    | Published CellProfiler features |

Test at least three APR configurations spanning conservative to aggressive representation settings. Record actual parameter values and reconstruction methods. Use identical downstream feature configurations for A, B, and C.

A versus B isolates the effects of APR conversion on measurements. A versus C measures the effects on the complete profiling workflow. D provides an external biological reference, not a requirement for numerical identity.

For storage comparisons, include original encoded files, APR files, and a lossless compressed dense baseline. Report JPEG size separately because JPEG is a visualization artifact, not an equivalent scientific representation.

Compare reconstruction error, intensity distributions, structural similarity, feature agreement, missingness, and perturbation-level profile agreement. Compare morphology features from fixed masks separately because their agreement is expected by construction.

The existing APR integration does not yet provide native segmentation or full native feature extraction. This experiment evaluates representation fidelity and cost; it does not establish native APR processing speedups.

## 5. Warehouse design

Use stable identifiers to connect all artifacts. A proposed implementation is DuckDB with Parquet measurement tables and referenced binary objects. Inline binary storage may also be evaluated if appropriate.

| Table               | Contents                                                                            |
| ------------------- | ----------------------------------------------------------------------------------- |
| experiments         | Dataset versions, run configuration, software and hardware                          |
| images              | Plate, well, field, channel, source location, dimensions                            |
| image_quality       | Whole-image and channel-level quality measurements                                  |
| image_artifacts     | JPEG, APR, reconstructed images if retained, and masks; locations, sizes, checksums |
| segmentation_runs   | Algorithms, parameters, quality, runtime, status                                    |
| objects             | Cell, nucleus, cytoplasm identities, coordinates, mask references                   |
| object_artifacts    | JPEG crops, APR crops, crop coordinates, representation settings                    |
| engineered_features | Full single-object measurements by condition and feature                            |
| profiles            | Image-, well-, and perturbation-level profiles                                      |
| reference_profiles  | Matching published CellProfiler profiles and provenance                             |
| benchmarks          | Stage-level and end-to-end resource measurements                                    |
| failures            | Errors, retries, unsupported operations, missing artifacts                          |

Include run identifiers, representation identifiers, segmentation identifiers, and provenance in derived records. Preserve raw measurements alongside processed profiles. Avoid requiring reconstructed dense images to be retained permanently unless needed for reproducibility or inspection.

## 6. Full performance benchmarking

Instrument every stage, including source reads, decoding, quality assessment, automatic segmentation, APR conversion, reconstruction, cropping, feature extraction, JPEG encoding, APR serialization, warehouse writes, profiling, and reporting.

| Category    | Measurements                                                        |
| ----------- | ------------------------------------------------------------------- |
| Time        | Wall-clock time, CPU time, per-stage latency, end-to-end runtime    |
| Memory      | Peak process and job memory, GPU memory where applicable            |
| Compute     | CPU utilization, thread counts, GPU utilization where applicable    |
| Throughput  | Images, pixels, cells, wells, and features processed per second     |
| Storage     | Input bytes, APR bytes, JPEG bytes, masks, features, warehouse size |
| I/O         | Bytes read and written, transfer time, read/write throughput        |
| Scaling     | Performance across worker counts, image sizes, and batch sizes      |
| Reliability | Failures, retries, missing measurements, completion rate            |
| Cost        | Compute and storage costs where rates are available                 |

Record hardware, software versions, concurrency, cache state, and resource limits. Use repeated benchmark runs on a fixed subset; report medians, variation, and tail latency. Separate cold and warm cache runs. Compare conditions on equivalent hardware and workloads. Measure APR conversion and reuse costs independently. Report profiling overhead separately where measurable.

Compare three storage access patterns on matched inputs: direct JUMP S3 access, Isilon as the normal research workflow, and local SSD as an optional compute baseline. Measure initial download and staging time separately from processing. Record storage backend, cache state, transfer bytes, and read/write throughput for each run. Report staging overhead for SSD runs and distinguish storage effects from APR compute effects. Avoid concurrent writes to the same DuckDB database from independent workers; consolidate worker outputs into the warehouse.

Where feasible, benchmark against the original CellProfiler pipeline on the same hardware. Published profiles alone do not provide a fair runtime comparison.

## 7. Profile generation and biological evaluation

Use PyCytominer to aggregate single-cell measurements into well-level profiles, normalize against appropriate controls, and apply consistent feature selection. Retain unfiltered and processed profiles.

For direct comparisons, use a shared feature set and consistent transformations fitted on the baseline or designated training data. Also evaluate each pipeline's full feature set separately. Match published CellProfiler profiles by plate, well, and perturbation metadata; document unmatched records and preprocessing differences.

Measure:

- Feature agreement and relative error by feature family and channel.
- Replicate consistency and percent replicating against a matched null distribution.
- Perturbation retrieval and similarity rankings.
- Agreement of perturbation-to-perturbation similarity matrices.
- Control separation, within-plate spatial effects, and cell-count differences.
- Relationships between image quality, segmentation choices, APR statistics, and profile stability.

Use held-out perturbations where feasible. Report uncertainty using well-level or perturbation-level resampling rather than treating individual cells as independent biological replicates. A single plate cannot establish cross-plate generalization. If the selected plate lacks treatment replicates, report replicate-based metrics as unavailable rather than treating fields or cells as independent treatment replicates.

## 8. UMAP and final reporting

Generate an HTML report with interactive UMAP plots and linked image previews. UMAP is a method for displaying high-dimensional profiles in two dimensions.

- Show original CP-Anywhere, APR-reconstructed, and published CellProfiler profiles in a shared embedding where compatible features and transformations permit.
- Fit UMAP on the baseline shared feature space and transform the comparison profiles using the same fitted model. Do not compare independently fitted coordinates as though they share a coordinate system.
- Color or filter by perturbation, control status, plate, representation, APR configuration, image quality, and segmentation algorithm.
- Connect matched well profiles to visualize displacement after APR conversion.
- Link representative points to JPEG images, segmentation overlays, APR artifact metadata, and quality measurements.
- Include separate exploratory UMAPs for APR statistics and full feature sets where useful.
- Record random seeds and UMAP parameters. Use quantitative biological metrics, not UMAP appearance alone, to judge fidelity.

Include benchmark tables and plots for runtime, memory, throughput, storage, feature agreement, replicate consistency, and compression-versus-biological-fidelity tradeoffs. Include failure summaries and a feature coverage report.

## 9. Decision criteria and next steps

Before inspecting results, define acceptable changes in replicate consistency, perturbation retrieval, and feature agreement, along with a minimum worthwhile storage or resource benefit. Set thresholds using baseline variability and scientific requirements.

- If APR preserves biological profiles and offers meaningful representation savings, prototype native APR intensity and gradient measurements using LibAPR or the existing APR backend. Weight particle contributions by represented area and validate against dense measurements.
- If APR preserves profiles but offers limited savings, evaluate larger images, 3D datasets, and repeated reuse before expanding native support.
- If APR substantially degrades profiles, identify sensitive channels and feature families and test less aggressive settings.

Treat native APR feature extraction, native segmentation, and learned embeddings as follow-up experiments. Their benefits must be measured independently.

## 10. Deliverables

- Reproducible CP-Anywhere single-plate `cpg0016-jump` processing workflow and configuration.
- Queryable warehouse with image quality metrics, JPEG and APR artifacts, masks, full engineered features, profiles, and benchmarks.
- Interactive UMAP and performance report with linked image inspection.
- Comparison with available published CellProfiler profiles.
- APR representation fidelity and efficiency report, including a decision on native feature development.

## References and project resources

- [Cell Painting Gallery](https://registry.opendata.aws/cellpainting-gallery/)
- [LibAPR](https://github.com/AdaptiveParticles/LibAPR)
- [PyCytominer](https://github.com/cytomining/pycytominer)

## Assumptions to verify

The exact CP-Anywhere and Dogscope feature inventories, automatic segmentation capabilities, APR crop support, and published JUMP reference profile locations have not been verified against current source code or dataset manifests for this plan. The warehouse schema, benchmark repetition strategy, and single-plate scope and smoke-test strategy are proposed design choices. Confirm them before execution. The Isilon mount, permissions, available quota, and exact selected plate size also remain to be verified.
