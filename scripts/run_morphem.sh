#!/usr/bin/env bash
# Run the MorphEm pass on the compute machine and retry it when it stops early
# (for example when the storage mount drops). Finished fields are skipped.
#
# Set GATE_LOG to a log file written by scripts/finalize.sh. While its last step marker
# is "--- benchmark", the pass is frozen (SIGSTOP) so the benchmarks see an idle machine.
#
# Environment: scripts/morphem_env.sh builds the virtual environment used here.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
export JUMP_BENCH_DATA_DIR="${JUMP_BENCH_DATA_DIR:-$HOME/mnt/bandicoot/jump-bench}"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH="${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH:-0.0.0.dev0}"
export HF_HUB_OFFLINE=1
VENV="${MORPHEM_VENV:-$HOME/jump-bench-scratch/morphem-venv}"
GATE_LOG="${GATE_LOG:-}"
ATTEMPTS="${ATTEMPTS:-6}"
cd "$(dirname "$0")/.."

for attempt in $(seq 1 "$ATTEMPTS"); do
  echo "--- attempt $attempt $(date -u +%FT%TZ)"
  "$VENV/bin/jump-bench" morphem "$@" &
  pid=$!
  state=run
  while kill -0 "$pid" 2>/dev/null; do
    want=run
    if [ -n "$GATE_LOG" ] && [ -f "$GATE_LOG" ]; then
      last=$(grep '^--- ' "$GATE_LOG" | tail -1)
      case "$last" in "--- benchmark"*) want=stop ;; esac
    fi
    if [ "$want" != "$state" ]; then
      if [ "$want" = stop ]; then kill -STOP "$pid"; else kill -CONT "$pid"; fi
      echo "$(date -u +%FT%TZ) pass ${want/stop/frozen}${want/run/running}"
      state=$want
    fi
    sleep 5
  done
  wait "$pid"
  code=$?
  echo "--- exit $code $(date -u +%FT%TZ)"
  if [ "$code" -eq 0 ]; then exit 0; fi
  sleep 120
done
exit 1
