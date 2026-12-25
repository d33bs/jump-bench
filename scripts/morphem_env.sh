#!/usr/bin/env bash
# Build the separate environment for the MorphEm pass (torch is not a project dependency).
# It reuses the pinned project versions from uv.lock and adds torch and transformers.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH="${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_JUMP_BENCH:-0.0.0.dev0}"
VENV="${MORPHEM_VENV:-$HOME/jump-bench-scratch/morphem-venv}"
cd "$(dirname "$0")/.."
uv venv --python 3.11 "$VENV"
uv export --frozen --no-dev --no-emit-project --no-hashes -o "$VENV/requirements.txt"
uv pip install --python "$VENV/bin/python" -r "$VENV/requirements.txt"
uv pip install --python "$VENV/bin/python" torch torchvision "transformers==4.46.3" huggingface_hub safetensors pytest
uv pip install --python "$VENV/bin/python" --no-deps -e .
"$VENV/bin/python" -c "import torch; print(torch.__version__, torch.cuda.is_available())"
