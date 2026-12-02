#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export MODEL_FAMILY=qwen3_5
export MODEL_TAG=qwen35_4b
export MODEL_PATH="${MODEL_PATH:-/data/zuoruifan/hf_cache/models--Qwen--Qwen3.5-4B/Qwen--Qwen3.5-4B/Qwen3.5-4B}"
export DISPLAY_SCRIPT_NAME=scripts/run_qwen35_4b_base_skill_unfrozen.sh

exec "$ROOT_DIR/scripts/run_qwen3vl4b_base_skill_unfrozen.sh" "$@"
