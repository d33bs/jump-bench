#!/usr/bin/env bash
# Steps of a second full run of the plate (for example after a CP-Anywhere upgrade).
# usage: scripts/rerun.sh STEP
#   stage     a new plate: download it (network only, safe to run beside other jobs)
#   prepare   a new plate: check the download, tune segmentation, copy the model
#   main      both plate runs (APR wells first), retrying when the storage mount drops
#   sweep     exploratory APR tolerances, condition B only (needs the main step)
#   finalize  analysis, comparison with the previous run, crops, benchmarks, report
#   morphem   MorphEm pass, frozen while the benchmarks run (needs a GPU)
#   final     sweep analysis, MorphEm analysis and the final report
#
# Settings come from the environment (set them once in a file and `source` it):
#   JUMP_BENCH_DATA_DIR    root of the new run (see scripts/new_data_root.sh)
#   JUMP_BENCH_SHARED_DIR  root that holds the downloaded images (a rerun of the same plate)
#   JUMP_BENCH_CONFIG      config file of the plate (default configs/cpg0016_plate.yaml)
#   SOURCE, BATCH, PLATE, MEAS   what to download for step `stage` (see scripts/stage_plate.sh)
#   MODELS_FROM            data root whose `models` folder `prepare` copies (else downloads it)
#   OTHER_ROOT, OTHER_PLATE, OTHER_RESULTS   another plate to set beside this one in the final report
#   PREVIOUS_ROOT, PREVIOUS_RESULTS, PREVIOUS_LABEL   the run to compare with
#   WAIT_FOR               space-separated names of jobs whose .exit file must exist (and be 0)
#                          in $LOG_DIR before this step starts
#   SWEEP_TOLERANCES       default 128,192,320,512
#   MORPHEM_VENV, LOG_DIR, FINALIZE_LOG
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH="${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH:-0.0.0.dev0}"
STEP="${1:?step: stage | prepare | main | sweep | finalize | morphem | final}"
LOG_DIR="${LOG_DIR:-$HOME/jump-bench-logs}"
SWEEP_TOLERANCES="${SWEEP_TOLERANCES:-128,192,320,512}"
cd "$(dirname "$0")/.."

for job in ${WAIT_FOR:-}; do
  while [ ! -f "$LOG_DIR/$job.exit" ]; do sleep 30; done
  if [ "$(cat "$LOG_DIR/$job.exit")" != 0 ]; then
    echo "job $job did not finish cleanly; not starting $STEP"
    exit 1
  fi
done

# run_with_retry LABEL COMMAND...: up to 30 attempts, 5 minutes apart
run_with_retry() {
  local label="$1"
  shift
  local attempt
  for attempt in $(seq 1 30); do
    if "$@"; then return 0; fi
    echo "$label: attempt $attempt failed; retry in 300 s"
    sleep 300
  done
  return 1
}

case "$STEP" in
  stage)
    run_with_retry stage scripts/stage_plate.sh || exit 1
    ;;
  prepare)
    uv run --no-sync jump-bench manifest --workers 8 || exit 1
    uv run --no-sync jump-bench tune --workers 4 || exit 1
    if [ -n "${MODELS_FROM:-}" ]; then
      mkdir -p "$JUMP_BENCH_DATA_DIR/models"
      cp -a "$MODELS_FROM/models/." "$JUMP_BENCH_DATA_DIR/models/" || exit 1
    else
      uv run --no-sync jump-bench morphem_download || exit 1
    fi
    ;;
  main)
    for set in apr rest; do
      run_with_retry "main_$set" uv run --no-sync jump-bench run \
        --run_id "main_$set" --well_set "$set" --workers 14 || exit 1
    done
    ;;
  sweep)
    # Condition B at extra tolerances. No segmenter is tuned for them, so condition C is skipped.
    # Wells outside the APR set only need APR size and fidelity, not features.
    run_with_retry sweep_apr uv run --no-sync jump-bench run --run_id sweep_apr \
      --well_set apr --apr_tolerances "$SWEEP_TOLERANCES" --skip_independent_segmentation True \
      --write_apr_files False --write_previews False --workers 14 || exit 1
    run_with_retry sweep_rest uv run --no-sync jump-bench run --run_id sweep_rest \
      --well_set rest --apr_tolerances "$SWEEP_TOLERANCES" --skip_independent_segmentation True \
      --skip_features True --write_apr_files False --write_previews False --workers 14 || exit 1
    ;;
  finalize)
    scripts/finalize.sh
    ;;
  morphem)
    export GATE_LOG="${FINALIZE_LOG:-$LOG_DIR/finalize.log}"
    scripts/run_morphem.sh
    ;;
  final)
    uv run --no-sync jump-bench apr_sweep_analyze --tolerances "$SWEEP_TOLERANCES" \
      --run_ids sweep_apr,sweep_rest --workers 8 || exit 1
    scripts/finalize_morphem.sh
    ;;
  *)
    echo "unknown step: $STEP" >&2
    exit 2
    ;;
esac
