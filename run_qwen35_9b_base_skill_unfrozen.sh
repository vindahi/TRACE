#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export MODEL_FAMILY=qwen3_5
export MODEL_TAG=qwen35_9b
export MODEL_PATH="${MODEL_PATH:-/data/zuoruifan/hf_cache/models--Qwen--Qwen3.5-9B/Qwen--Qwen3.5-9B/Qwen--Qwen3.5-9B}"
export GPU_CSV="${GPU_CSV:-0,2,7}"
export DISPLAY_SCRIPT_NAME=scripts/run_qwen35_9b_base_skill_unfrozen.sh

exec "$ROOT_DIR/scripts/run_qwen3vl4b_base_skill_unfrozen.sh" "$@"
