#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export MODEL_FAMILY=qwen3_vl
export MODEL_TAG=qwen3vl8b
export MODEL_PATH="${MODEL_PATH:-/data/zuoruifan/hf_cache/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/Qwen3-VL-8B-Instruct}"
export GPU_CSV="${GPU_CSV:-0,2}"
export REQUIRED_GPU_COUNT=2
export MIN_VLLM_GPUS=2
export DISPLAY_SCRIPT_NAME=scripts/run_qwen3vl8b_base_skill_unfrozen.sh

exec "$ROOT_DIR/scripts/run_qwen3vl4b_base_skill_unfrozen.sh" "$@"
