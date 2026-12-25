#!/usr/bin/env bash
# Stage one JUMP plate from the public S3 bucket to the data root.
# Defaults to source_4 / BR00126113. Set SOURCE, BATCH, PLATE and MEAS for another plate
# (the values of dataset.source, batch, plate and measurement in its config).
# Resumable: `aws s3 sync` skips files whose size and mtime already match.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
ROOT="${JUMP_BENCH_DATA_DIR:-$HOME/mnt/bandicoot/jump-bench}"
SOURCE="${SOURCE:-source_4}"
BATCH="${BATCH:-2021_08_23_Batch12}"
PLATE="${PLATE:-BR00126113}"
MEAS="${MEAS:-BR00126113__2021-09-01T07_05_07-Measurement1}"
SRC="s3://cellpainting-gallery/cpg0016-jump/$SOURCE"
AWS=(uvx --from awscli aws s3)
OPT=(--no-sign-request --only-show-errors)
mkdir -p "$ROOT/raw" "$ROOT/reference" "$ROOT/manifests"
echo "--- start $(date -u +%FT%TZ)"
echo "--- reference files"
"${AWS[@]}" sync "${OPT[@]}" "$SRC/workspace/profiles/$BATCH/$PLATE/" "$ROOT/reference/$SOURCE/workspace/profiles/$BATCH/$PLATE/"
"${AWS[@]}" sync "${OPT[@]}" "$SRC/workspace/load_data_csv/$BATCH/$PLATE/" "$ROOT/reference/$SOURCE/workspace/load_data_csv/$BATCH/$PLATE/"
"${AWS[@]}" sync "${OPT[@]}" --exclude "*.sqlite" "$SRC/workspace/backend/$BATCH/$PLATE/" "$ROOT/reference/$SOURCE/workspace/backend/$BATCH/$PLATE/"
echo "--- illumination functions $(date -u +%FT%TZ)"
"${AWS[@]}" sync "${OPT[@]}" "$SRC/images/$BATCH/illum/$PLATE/" "$ROOT/raw/$SOURCE/images/$BATCH/illum/$PLATE/"
echo "--- fluorescence images (ch1-ch5) $(date -u +%FT%TZ)"
"${AWS[@]}" sync "${OPT[@]}" --exclude "*" --include "Assaylayout/*" --include "Images/*-ch[1-5]sk1fk1fl1.tiff" \
  "$SRC/images/$BATCH/images/$MEAS/" "$ROOT/raw/$SOURCE/images/$BATCH/images/$MEAS/"
echo "--- done $(date -u +%FT%TZ)"
