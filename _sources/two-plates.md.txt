# Plate 1 and plate 2 side by side

This page compares the two plates run with CP-Anywhere 0.0.10. The numbers come from `jump-bench compare_plates` and the stage timings of each run. The decision thresholds are the same for both plates. They were set before any profile result existed, and they were not changed.

|                 | Plate 1                 | Plate 2                                                |
| --------------- | ----------------------- | ------------------------------------------------------ |
| Plate           | `BR00126113`            | `BR00127145`                                           |
| Batch           | `2021_08_23_Batch12`    | `2021_08_30_Batch13`                                   |
| Source          | `source_4`              | `source_4`                                             |
| Wells, fields   | 384 wells, 3,456 fields | 384 wells, 3,455 fields                                |
| Fields that ran | 3,456, all ok           | 3,455, all ok (the missing field was not investigated) |
| APR subset      | 46 wells                | 46 wells                                               |

Both plates are JUMP-Target compound plates from the same source. They are two plates, not two datasets. Nothing here says how the result holds on other sources, other plate types or 3D images.

## The short answer

- Both plates give the same answer for APR tolerances 16 to 448. Tolerances up to 256 keep the features but save too little space. Tolerances 320, 384 and 448 pass both the fidelity bar and the storage bar on both plates.
- Above 448 the plates disagree. Plate 2 passes both bars up to 1024. Plate 1 fails the fidelity bar from 512. The only bar that fails on plate 1 is the share of features with a Pearson correlation of at least 0.9, and it misses by a small amount (0.8955 against 0.90 at 512).
- Re-segmenting on the APR image (condition C) did not pass both bars at any tolerance on either plate. It was only run at four tolerances.
- The MorphEm embeddings were only run at tolerances 16, 64, 256 and 1024. They do not cover the 320 to 448 window, so "passes both" below rests on CellProfiler-style features only.

## APR verdicts by tolerance (condition B, images rebuilt from APR)

The fidelity bar needs all four of these to hold against the dense baseline on the same wells:

- median feature Pearson of at least 0.95
- at least 90% of features with Pearson of at least 0.9
- percent replicating drops by no more than 10 points
- replicate correlation and replicate mAP each drop by no more than 0.05

The storage bar is a ratio of at least 2.0 (lossless dense bytes divided by APR bytes).

| Tolerance | Storage ratio (1 / 2) | Median Pearson (1 / 2) | Features with Pearson ≥ 0.9 (1 / 2) | Verdict plate 1 | Verdict plate 2 |
| --------- | --------------------- | ---------------------- | ----------------------------------- | --------------- | --------------- |
| 16        | 0.63 / 0.62           | 1.0000 / 1.0000        | 0.999 / 0.999                       | fidelity only   | fidelity only   |
| 64        | 1.08 / 1.10           | 1.0000 / 1.0000        | 0.966 / 0.986                       | fidelity only   | fidelity only   |
| 128       | 1.40 / 1.42           | 1.0000 / 1.0000        | 0.947 / 0.979                       | fidelity only   | fidelity only   |
| 192       | 1.69 / 1.69           | 0.9999 / 1.0000        | 0.932 / 0.974                       | fidelity only   | fidelity only   |
| 256       | 1.97 / 1.95           | 0.9997 / 1.0000        | 0.920 / 0.966                       | fidelity only   | fidelity only   |
| 320       | 2.26 / 2.21           | 0.9996 / 0.9999        | 0.914 / 0.964                       | passes both     | passes both     |
| 384       | 2.55 / 2.48           | 0.9993 / 0.9998        | 0.904 / 0.959                       | passes both     | passes both     |
| 448       | 2.86 / 2.77           | 0.9992 / 0.9998        | 0.901 / 0.954                       | passes both     | passes both     |
| 512       | 3.17 / 3.06           | 0.9990 / 0.9997        | 0.896 / 0.952                       | storage only    | passes both     |
| 640       | 3.83 / 3.68           | 0.9987 / 0.9994        | 0.894 / 0.949                       | storage only    | passes both     |
| 768       | 4.52 / 4.34           | 0.9983 / 0.9991        | 0.889 / 0.946                       | storage only    | passes both     |
| 1024      | 6.04 / 5.78           | 0.9975 / 0.9984        | 0.876 / 0.937                       | storage only    | passes both     |

Eight of the twelve tolerances give the same verdict on both plates. The four that differ (512 and up) differ for one reason, the share of features with Pearson at least 0.9. On plate 1, tolerance 448 passes by only 0.001 (0.9006 against 0.90), so the edge of the window on plate 1 is thin.

The storage ratio is almost the same on both plates (within 0.3). This is the stable part of the result. Lossless APR is bigger than lossless dense compression (ratio about 0.5), and the saving only appears with a lossy tolerance.

### Replicate metrics rise with the tolerance

On both plates, median replicate correlation goes up as the tolerance goes up. On plate 1 it goes from 0.737 (tolerance 16) to 0.816 (768). On plate 2 it goes from 0.820 to 0.872. The bars only check for drops, so this does not affect the verdicts. A likely cause is that APR smooths noise. This is a guess, and it was not tested. It does not show that APR gives better profiles. The percent replicating figures move in steps of 5.3 points here, which points to 19 perturbations in the 46-well subset (inferred from the step size, not counted). One perturbation changes the figure by that much.

### Condition C (re-segment on the APR image)

| Tolerance | Verdict plate 1 | Verdict plate 2 |
| --------- | --------------- | --------------- |
| 16        | fidelity only   | fidelity only   |
| 64        | fidelity only   | fidelity only   |
| 256       | fidelity only   | fidelity only   |
| 1024      | storage only    | storage only    |

No tolerance passes both bars. At 1024 the median feature Pearson is 0.933 on plate 1 and 0.976 on plate 2, and the share of features at or above 0.9 is 0.567 and 0.740.

## MorphEm (embeddings, a separate pass)

| Tolerance | Condition B well-profile correlation (1 / 2) | Condition B median cell cosine (1 / 2) | Verdict (both plates) |
| --------- | -------------------------------------------- | -------------------------------------- | --------------------- |
| 16        | 1.000 / 1.000                                | 1.000 / 1.000                          | fidelity only         |
| 64        | 1.000 / 1.000                                | 1.000 / 1.000                          | fidelity only         |
| 256       | 0.984 / 0.989                                | 0.999 / 0.999                          | fidelity only         |
| 1024      | 0.546 / 0.626                                | 0.944 / 0.961                          | storage only          |

The verdicts are the same on both plates. The well-profile correlation falls far below the 0.95 bar between 256 and 1024. The embeddings were not run at 320, 384 or 448, so the edge is not located. The "passes both" verdict at 320 to 448 still needs this check.

## Cell counts against the published CellProfiler profiles

|                                        | Plate 1 | Plate 2 |
| -------------------------------------- | ------- | ------- |
| Nuclei found by CP-Anywhere            | 452,731 | 452,155 |
| Nuclei in the published profiles       | 460,835 | 453,149 |
| Share of the published count           | 98.2%   | 99.8%   |
| Per-well count Pearson                 | 0.993   | 0.9998  |
| Wells within 5% of the published count | 86%     | 98%     |
| Wells with a flagged field             | 81      | 65      |

In plate 1 wells with a flagged field (for example saturated images), only 37% of wells are within 5%. In plate 2 the same figure is 89%. Wells without a flagged field are within 5% in 99.7% (plate 1) and 100% (plate 2) of cases.

The published counts are also what real CellProfiler 4.2.8 gives in the container on every field of both plates (460,835 nuclei on plate 1 and 453,149 on plate 2, with no field differing). See "Time against traditional CellProfiler" in the README.

## Agreement with the published profile, by feature family

Median Pearson correlation between CP-Anywhere well profiles and the published profiles:

| Family              | Features | Plate 1 | Plate 2 |
| ------------------- | -------- | ------- | ------- |
| Texture             | 3,120    | 0.987   | 0.966   |
| Granularity         | 320      | 0.978   | 0.986   |
| Intensity           | 280      | 0.973   | 0.937   |
| Neighbors           | 21       | 0.966   | 0.984   |
| Location            | 30       | 0.958   | 0.994   |
| Colocalization      | 204      | 0.911   | 0.935   |
| Radial distribution | 180      | 0.801   | 0.797   |
| Shape (AreaShape)   | 162      | 0.419   | 0.732   |

Shape is the weakest family on both plates and varies the most between them. Radial distribution is next. A comparison on real CellProfiler label images, not on separate segmentations, is needed to say how much of this is the segmentation and how much is the measurement code. That work is planned and has not been done.

## Whole-plate profile metrics (dense baseline)

|                              | Plate 1 | Plate 2 |
| ---------------------------- | ------- | ------- |
| Features after selection     | 448     | 599     |
| Percent replicating          | 63.2%   | 84.2%   |
| Median replicate correlation | 0.840   | 0.882   |
| Replicate mAP                | 0.517   | 0.699   |

The selected feature sets differ (151 more features on plate 2), so these two columns are not a clean test of the method. They show that the plates differ in how well their replicates agree. They do not show that one plate was processed better.

## Time

CP-Anywhere, baseline condition (dense images), feature extraction stage per field:

| Run                                    | Median per field | CPU-hours per plate |
| -------------------------------------- | ---------------- | ------------------- |
| Plate 1, CP-Anywhere 0.0.9 (first run) | 255 s            | 269                 |
| Plate 1, CP-Anywhere 0.0.10            | 29.2 s           | 28.8                |
| Plate 2, CP-Anywhere 0.0.10            | 27.6 s           | 25.7                |

Plate 2 is slightly faster than plate 1 with the same code. The large drop from 0.0.9 to 0.0.10 comes from the granularity step.

Traditional CellProfiler 4.2.8 (the published JUMP pipeline, in a container) was run on every field of both plates, on the same machine, with 14 workers. The CP-Anywhere side is the 0.0.10 run of each plate.

|                                                     | Plate 1           | Plate 2           |
| --------------------------------------------------- | ----------------- | ----------------- |
| Fields, failures                                    | 3,456, none       | 3,455, none       |
| CellProfiler wall time                              | 20.2 h            | 19.8 h            |
| CellProfiler CPU time                               | 283.6 CPU-hours   | 278.2 CPU-hours   |
| CP-Anywhere CPU time (same stages)                  | 33.8 CPU-hours    | 30.5 CPU-hours    |
| Ratio of summed CPU time                            | 8.4               | 9.1               |
| Median per field, CellProfiler / CP-Anywhere        | 314 s / 34 s      | 303 s / 33 s      |
| Median of per-field ratios (5th to 95th percentile) | 9.2 (3.8 to 11.7) | 9.1 (7.6 to 11.4) |
| Peak memory, CellProfiler (mean / max)              | 1.41 / 1.98 GB    | 1.36 / 1.97 GB    |
| Nuclei, cells, cytoplasm objects against published  | 460,835 = 460,835 | 453,149 = 453,149 |
| Columns identical to published, least in any field  | 99.9%             | 99.9%             |

CellProfiler's own cost is almost the same on both plates (278 against 284 CPU-hours). The ratio differs by 0.7 mostly because CP-Anywhere was cheaper on plate 2. CellProfiler spends about 75% of its time in four modules on both plates: texture (26%), granularity (24%), colocalization (18 to 19%) and image quality (7%).

CellProfiler also computes more (brightfield and about 2,000 columns per object table against about 1,170), so the ratio compares the full work of each tool. It is an upper bound on the speed gain for the same output. It will shrink as CP-Anywhere adds the missing features.

## What is not settled

- Two plates from one source. The 512 to 1024 tolerances give different verdicts on them. A third plate would show which one is typical.
- The replicate figures rest on a 46-well subset and about 19 perturbations. One perturbation moves the percent replicating by 5.3 points.
- MorphEm was not run at the tolerances that pass both bars.
- The timing ratio is for one machine (8 cores, 14 workers). It ran twice, once per plate, and the two ratios agree within 1.
- The condition C (re-segmentation) results cover four tolerances.
- The shape and radial families disagree with the published profiles, and the cause is not separated yet.
