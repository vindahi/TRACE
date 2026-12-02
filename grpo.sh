#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export METHOD=grpo
exec "$ROOT_DIR/scripts/run_method.sh" "$@"
