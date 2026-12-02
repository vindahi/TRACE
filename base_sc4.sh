#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export METHOD=base_sc4
export MIN_VLLM_GPUS="${MIN_VLLM_GPUS:-2}"
exec "$ROOT_DIR/scripts/run_method.sh" "$@"
