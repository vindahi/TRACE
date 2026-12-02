#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export METHOD=skill
export MIN_VLLM_GPUS="${MIN_VLLM_GPUS:-2}"
CONFIG="${CONFIG:-configs/visual_open.yaml}"
export CONFIG
if [[ -z "${INIT_SKILL_BANK_PATH:-}" && "$CONFIG" != *coldstart* ]]; then
  read -r CONFIG_LOG_MARK CONFIG_LOG_GROUP <<< "$(python - "$CONFIG" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    config = yaml.safe_load(handle) or {}
runtime = config.get("runtime") or {}
print(runtime.get("log_mark") or "v1", runtime.get("log_group") or "")
PY
)"
  COLDSTART_GROUP="${LOG_GROUP:-${CONFIG_LOG_GROUP:-$(date +%Y%m%d)_${CONFIG_LOG_MARK}}}"
  COLDSTART_BANK="$ROOT_DIR/logs/$COLDSTART_GROUP/coldstart/skill_bank.yaml"
  if [[ -f "$COLDSTART_BANK" ]]; then
    export INIT_SKILL_BANK_PATH="$COLDSTART_BANK"
    export FREEZE_LOADED_BANK="${FREEZE_LOADED_BANK:-1}"
  elif [[ "$CONFIG" == "configs/visual_open.yaml" ]]; then
    printf 'cold-start skill bank not found for log group %s: %s\n' "$COLDSTART_GROUP" "$COLDSTART_BANK" >&2
    printf 'Run the coldstart experiment first or set INIT_SKILL_BANK_PATH explicitly.\n' >&2
    exit 2
  fi
fi
exec "$ROOT_DIR/scripts/run_method.sh" "$@"
