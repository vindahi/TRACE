#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ENV_NAME="${ENV_NAME:-skill_vllm}"
CACHE_ROOT="${SKILL_VLLM_CACHE_ROOT:-$ROOT_DIR/.cache/skill_vllm_install}"
export TMPDIR="$CACHE_ROOT/tmp"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  conda run -n "$ENV_NAME" python -m pip install -r environment/skill_vllm.pip.txt
else
  conda env create -n "$ENV_NAME" -f environment/skill_vllm.yml
fi

conda run -n "$ENV_NAME" python - <<'PY'
import torch
import transformers
import vllm

print(f"torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"transformers={transformers.__version__}")
print(f"vllm={vllm.__version__}")
PY
