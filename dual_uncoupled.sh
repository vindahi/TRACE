#!/usr/bin/env bash
set -euo pipefail

# 统一单方法运行脚本：dual_uncoupled。

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$ROOT_DIR/data/raw/hf_home}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$ROOT_DIR/.cache/vllm}"
export CONDA_ENV="${CONDA_ENV:-skill_vllm}"
export CONFIG="${CONFIG:-configs/slake_skill.yaml}"

if [[ -f "$ROOT_DIR/data/raw/hf/BoKelvin___slake/default/0.0.0/a9083ce6c34ac3ffb17671a605962924d8a8f9e9/slake-test.arrow" ]]; then
  export HF_DATASETS_OFFLINE=1
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

conda run --no-capture-output -n "$CONDA_ENV" python scripts/run_experiment.py \
  --config "$CONFIG" \
  --method dual_uncoupled \
  "$@"
