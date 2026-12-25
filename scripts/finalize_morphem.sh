#!/usr/bin/env bash
# After scripts/run_morphem.sh has embedded every field: MorphEm analysis, warehouse and report.
# Set OTHER_ROOT and OTHER_PLATE (and OTHER_RESULTS) to set another plate's results beside this one.
# Set PREVIOUS_ROOT to also compare the embeddings with an earlier run of the same fields.
# Run on the compute machine. Needs the results of `jump-bench analyze` (storage table).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export JUMP_BENCH_DATA_DIR="${JUMP_BENCH_DATA_DIR:-$HOME/mnt/bandicoot/jump-bench}"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH="${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH:-0.0.0.dev0}"
RUNS="${RUNS:-main_apr,main_rest}"
WORKERS="${WORKERS:-8}"
cd "$(dirname "$0")/.."
echo "--- morphem analysis $(date -u +%FT%TZ)"
uv run --no-sync jump-bench morphem_analyze --workers "$WORKERS"
if [ -n "${PREVIOUS_ROOT:-}" ]; then
  echo "--- compare MorphEm with previous run $(date -u +%FT%TZ)"
  uv run --no-sync jump-bench compare_morphem_runs --previous_root "$PREVIOUS_ROOT"
fi
if [ -n "${OTHER_ROOT:-}" ]; then
  echo "--- compare with the other plate $(date -u +%FT%TZ)"
  uv run --no-sync jump-bench compare_plates --other_root "$OTHER_ROOT" \
    --other_plate "${OTHER_PLATE:?set OTHER_PLATE with OTHER_ROOT}" \
    ${OTHER_RESULTS:+--other_results "$OTHER_RESULTS"}
fi
echo "--- warehouse $(date -u +%FT%TZ)"
uv run --no-sync jump-bench warehouse
echo "--- report $(date -u +%FT%TZ)"
uv run --no-sync jump-bench report --run_ids "$RUNS" --out "$JUMP_BENCH_DATA_DIR/reports/site"
echo "--- done $(date -u +%FT%TZ)"
