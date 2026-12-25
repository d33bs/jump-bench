#!/usr/bin/env bash
# Make a second data root that re-runs the plate with the same inputs.
# usage: scripts/new_data_root.sh OLD_ROOT NEW_ROOT
# The images, reference files and model weights stay where they are. Run the new
# root with JUMP_BENCH_SHARED_DIR=OLD_ROOT (network file systems may not allow symlinks).
# The tuned segmenters are copied so that segmentation settings stay the same.
# Everything the run writes (features, masks, APR files, profiles, reports) is new.
set -euo pipefail
OLD="$1"
NEW="$2"
[ -d "$OLD/raw" ] || { echo "no raw folder under $OLD" >&2; exit 1; }
[ ! -e "$NEW/warehouse" ] || { echo "$NEW already has a warehouse" >&2; exit 1; }
mkdir -p "$NEW/warehouse/segmentation" "$NEW/benchmarks" "$NEW/reports" "$NEW/cache"
cp -a "$OLD/manifests" "$NEW/manifests"
cp -a "$OLD"/warehouse/segmentation/*.json "$OLD"/warehouse/segmentation/*.pkl "$NEW/warehouse/segmentation/"
echo "created $NEW. Run with: export JUMP_BENCH_DATA_DIR=$NEW JUMP_BENCH_SHARED_DIR=$OLD"
