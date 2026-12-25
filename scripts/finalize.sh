#!/usr/bin/env bash
# Run every step that follows the two plate runs: analysis, crops, benchmarks and report.
# Set PREVIOUS_ROOT (and PREVIOUS_RESULTS, PREVIOUS_LABEL) to add a comparison with an earlier run.
# Run on the compute machine. Wait for the `run` jobs to finish first (nothing else may use the CPUs
# while benchmarks run, because they measure timing).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export JUMP_BENCH_DATA_DIR="${JUMP_BENCH_DATA_DIR:-$HOME/mnt/bandicoot/jump-bench}"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH="${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH:-0.0.0.dev0}"
RUNS="${RUNS:-main_apr,main_rest}"
WORKERS="${WORKERS:-14}"
cd "$(dirname "$0")/.."
echo "--- sync environment $(date -u +%FT%TZ)"
uv sync --frozen
echo "--- analyze $(date -u +%FT%TZ)"
uv run --no-sync jump-bench analyze --run_ids "$RUNS" --workers "$WORKERS"
if [ -n "${PREVIOUS_ROOT:-}" ]; then
  echo "--- compare with previous run $(date -u +%FT%TZ)"
  uv run --no-sync jump-bench compare_runs --previous_root "$PREVIOUS_ROOT" \
    ${PREVIOUS_RESULTS:+--previous_results "$PREVIOUS_RESULTS"} \
    --label "${PREVIOUS_LABEL:-previous run}" --sample "${COMPARE_SAMPLE:-200}"
fi
echo "--- crops $(date -u +%FT%TZ)"
uv run --no-sync jump-bench crops
echo "--- benchmark $(date -u +%FT%TZ)"
uv run --no-sync jump-bench benchmark
echo "--- warehouse $(date -u +%FT%TZ)"
uv run --no-sync jump-bench warehouse
echo "--- report $(date -u +%FT%TZ)"
uv run --no-sync jump-bench report --run_ids "$RUNS" --out "$JUMP_BENCH_DATA_DIR/reports/site"
echo "--- done $(date -u +%FT%TZ)"
