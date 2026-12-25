# MorphEm embeddings

This is a separate pass. It runs after the main run and does not change the decision on native APR features. That decision rests on the engineered features.

## What it does

MorphEm is a ViT-Small model trained with DINO on CHAMMI-75. It looks at one channel at a time and gives 384 numbers per channel. A five-channel crop gives 1,920 numbers.

1. Find every nucleus in a field with the baseline segmentation.
1. Cut a 128 pixel crop around each nucleus (76.5 µm). The crop is illumination-corrected and scaled to 8 bits on its own. Camera-saturated pixels stay at 255. The model replaces them with seeded noise, as the model card says.
1. Resize to 224 pixels and embed each channel.
1. Write one Parquet file per field and condition.

The model is the pinned revision `0e8d58787421f83f975634d72420d85c5dfc9c2c`. The weights are downloaded once, never during a run. The code checks that a GPU is present and stops if not.

## Conditions

| Condition | Images            | Nuclei                                 | Fields      |
| --------- | ----------------- | -------------------------------------- | ----------- |
| A         | original          | baseline segmentation                  | every field |
| B         | APR-reconstructed | the same nuclei as A                   | APR subset  |
| C         | APR-reconstructed | found again on the reconstructed image | APR subset  |

B and A share nuclei, so cells match one to one. C cells are matched to A by nearest center, within 8 pixels.

## How it is judged

All thresholds are in `configs/cpg0016_plate.yaml` under `morphem`. They were fixed before any MorphEm result existed.

- Median cosine of matched cells, B against A: at least 0.95.
- Median Pearson correlation of well profiles, APR against A on the same fields: at least 0.95.
- Percent replicating, replicate correlation and replicate mAP may not drop by more than the same limits as the engineered features.
- Size ratio against lossless dense compression of at least 2.

A well profile is the median over the cells of the well. Cells that sit near the image edge are left out when more than 25% of their crop is outside the image. Profiles are normalized to the negative controls of the baseline, like the engineered profiles.

## Check against the model card

The batched transform on the GPU was compared with the model card's own transform (as used in the ReRx project) on the real model. The largest difference in an embedding value was 2e-5, which is float32 rounding. One deliberate difference: the ReRx batch function adds saturation noise to the first crop of a batch only. This code adds it to every crop.

## Where things are

- Embeddings: `warehouse/morphem/cells/<condition>/<well>/<field>.parquet`
- Timing and failures: `warehouse/morphem/timing` and `warehouse/morphem/failures`
- Run records: `warehouse/morphem/experiment_*.json`
- Well profiles: `warehouse/profiles/morphem_*.parquet`
- Result tables: `morphem_*` files in the results folder, and `result_morphem_*` tables in DuckDB.
- DuckDB views: `morphem_cells_<condition>` and `profile_morphem_*`.
