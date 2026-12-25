#!/usr/bin/env bash
# Build the CellProfiler Apptainer image on a Linux machine, without root.
#
# Installs Apptainer from conda-forge (if `apptainer` is not on PATH), then builds
# containers/cellprofiler.def into $CP_SIF (default ~/jump-bench-scratch/cellprofiler.sif).
# Safe to run again: an existing image is kept.
set -euo pipefail
if [ "$(uname -s)" != Linux ]; then
  echo "cellprofiler_env.sh must run on Linux (Apptainer does not run on macOS)" >&2
  exit 1
fi
SIF="${CP_SIF:-$HOME/jump-bench-scratch/cellprofiler.sif}"
ENV_DIR="${APPTAINER_ENV:-$HOME/apptainer-env}"
cd "$(dirname "$0")/.."
if ! command -v apptainer >/dev/null 2>&1; then
  if [ ! -x "$ENV_DIR/bin/apptainer" ]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda create -y -q -p "$ENV_DIR" -c conda-forge --override-channels apptainer
  fi
  export PATH="$ENV_DIR/bin:$PATH"
fi
apptainer --version
mkdir -p "$(dirname "$SIF")"
if [ ! -s "$SIF" ]; then
  apptainer build "$SIF.tmp" containers/cellprofiler.def
  mv "$SIF.tmp" "$SIF"
fi
apptainer run --cleanenv "$SIF" --version
sha256sum "$SIF"
