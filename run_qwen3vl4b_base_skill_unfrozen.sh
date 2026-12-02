#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL_FAMILY="${MODEL_FAMILY:-qwen3_vl}"
MODEL_TAG="${MODEL_TAG:-qwen3vl4b}"
MODEL_PATH="${MODEL_PATH:-/data/zuoruifan/hf_cache/models--Qwen--Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct/}"
GPU_CSV="${GPU_CSV:-0,2}"
LOG_GROUP="${LOG_GROUP:-$(date +%Y%m%d)_visual_open_${MODEL_TAG}_unfrozen_v1}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/visual_open.yaml}"
COLDSTART_CONFIG="${COLDSTART_CONFIG:-configs/slake_datasetnew_coldstart200_skill_cuda47.yaml}"
COLDSTART_MANIFEST="${COLDSTART_MANIFEST:-datasetnew/slake_coldstart_closed_easy_200.json}"
COLDSTART_DATASET_NAME="${COLDSTART_DATASET_NAME:-datasetnew_coldstart200}"
COLDSTART_MAX_SAMPLES="${COLDSTART_MAX_SAMPLES:-200}"
BASE_MANIFEST="${BASE_MANIFEST:-dataset_visual_open_1000/slake_coldstart_200_eval_800.json}"
BASE_DATASET_NAME="${BASE_DATASET_NAME:-dataset_visual_open_1000}"
BASE_MAX_SAMPLES="${BASE_MAX_SAMPLES:-1000}"
SKILL_MANIFEST="${SKILL_MANIFEST:-dataset_visual_open_1000/slake_eval_800.json}"
SKILL_DATASET_NAME="${SKILL_DATASET_NAME:-dataset_visual_open_800}"
SKILL_MAX_SAMPLES="${SKILL_MAX_SAMPLES:-800}"
COMBINED_PROTOCOL_NAME="${COMBINED_PROTOCOL_NAME:-coldstart${COLDSTART_MAX_SAMPLES}_plus_eval${SKILL_MAX_SAMPLES}}"
SUMMARY_METHODS="${SUMMARY_METHODS:-base,bs4,skill,grpo,our}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.92}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-65536}"
COLDSTART_BACKEND="${COLDSTART_BACKEND:-auto}"
REQUIRED_GPU_COUNT="${REQUIRED_GPU_COUNT:-0}"
COLDSTART_MIN_VLLM_GPUS=2
if [[ "$REQUIRED_GPU_COUNT" != "0" ]]; then
  COLDSTART_MIN_VLLM_GPUS="$REQUIRED_GPU_COUNT"
fi
export COLDSTART_MANIFEST COLDSTART_DATASET_NAME COLDSTART_MAX_SAMPLES
export BASE_MANIFEST BASE_DATASET_NAME BASE_MAX_SAMPLES
export SKILL_MANIFEST SKILL_DATASET_NAME SKILL_MAX_SAMPLES COMBINED_PROTOCOL_NAME
export SUMMARY_METHODS
RESUME=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)
      GPU_CSV="${2:?--gpus requires a comma-separated GPU list}"
      shift 2
      ;;
    --gpus=*)
      GPU_CSV="${1#*=}"
      shift
      ;;
    --model-family)
      MODEL_FAMILY="${2:?--model-family requires a model family}"
      shift 2
      ;;
    --model-family=*)
      MODEL_FAMILY="${1#*=}"
      shift
      ;;
    --model-path)
      MODEL_PATH="${2:?--model-path requires a model directory}"
      shift 2
      ;;
    --model-path=*)
      MODEL_PATH="${1#*=}"
      shift
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --fresh | --no-resume)
      RESUME=0
      shift
      ;;
    -h | --help)
  printf 'Usage: %s [--gpus 0,2[,7...]] [--model-family FAMILY] [--model-path PATH] [--fresh|--resume]\n\n' \
        "${DISPLAY_SCRIPT_NAME:-scripts/run_qwen3vl4b_base_skill_unfrozen.sh}"
      cat <<'EOF'
Runs, in order:
  1. 200-sample cold start with vLLM to build the skill bank
  2. Base on canonical coldstart200-then-eval800 manifest
  3. Skill on eval800 with the loaded bank left unfrozen

Environment overrides:
  LOG_GROUP, GPU_CSV, MODEL_FAMILY, MODEL_TAG, MODEL_PATH
  EVAL_CONFIG, COLDSTART_CONFIG
  COLDSTART_MANIFEST, COLDSTART_DATASET_NAME, COLDSTART_MAX_SAMPLES
  BASE_MANIFEST, BASE_DATASET_NAME, BASE_MAX_SAMPLES
  SKILL_MANIFEST, SKILL_DATASET_NAME, SKILL_MAX_SAMPLES
  VLLM_GPU_MEMORY_UTILIZATION, VLLM_MAX_NUM_SEQS, VLLM_MAX_NUM_BATCHED_TOKENS
EOF
      exit 0
      ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done

for path in "$MODEL_PATH" "$EVAL_CONFIG" "$COLDSTART_CONFIG" \
  "$COLDSTART_MANIFEST" "$BASE_MANIFEST" "$SKILL_MANIFEST"; do
  if [[ ! -e "$path" ]]; then
    printf 'required path not found: %s\n' "$path" >&2
    exit 2
  fi
done

for count in "$COLDSTART_MAX_SAMPLES" "$BASE_MAX_SAMPLES" "$SKILL_MAX_SAMPLES"; do
  if [[ ! "$count" =~ ^[1-9][0-9]*$ ]]; then
    printf 'sample count must be a positive integer: %s\n' "$count" >&2
    exit 2
  fi
done

IFS=',' read -r -a GPU_IDS <<< "$GPU_CSV"
if [[ ${#GPU_IDS[@]} -lt 2 ]]; then
  printf 'GPU list must contain at least two ids: %s\n' "$GPU_CSV" >&2
  exit 2
fi
if [[ "$REQUIRED_GPU_COUNT" != "0" ]]; then
  if [[ ! "$REQUIRED_GPU_COUNT" =~ ^[1-9][0-9]*$ ]] || [[ ${#GPU_IDS[@]} -ne "$REQUIRED_GPU_COUNT" ]]; then
    printf 'this launcher requires exactly %s GPUs, got %s: %s\n' \
      "$REQUIRED_GPU_COUNT" "${#GPU_IDS[@]}" "$GPU_CSV" >&2
    exit 2
  fi
fi
for gpu_id in "${GPU_IDS[@]}"; do
  if [[ ! "$gpu_id" =~ ^[0-9]+$ ]] || ! nvidia-smi -i "$gpu_id" >/dev/null 2>&1; then
    printf 'GPU index is unavailable: %s\n' "$gpu_id" >&2
    exit 2
  fi
done

RUN_DIR="$ROOT_DIR/logs/$LOG_GROUP"
RUNNER_DIR="$RUN_DIR/runner"
RUNNER_LOG="$RUNNER_DIR/base_skill_unfrozen.log"
STATUS_FILE="$RUNNER_DIR/base_skill_unfrozen.status.tsv"

if [[ "$RESUME" == "0" ]] && [[ -e "$RUN_DIR/coldstart/traces.jsonl" || -e "$RUN_DIR/base/traces.jsonl" || -e "$RUN_DIR/skill/traces.jsonl" ]]; then
  printf 'fresh run refuses to reuse existing results: %s\n' "$RUN_DIR" >&2
  printf 'choose a new LOG_GROUP or use --resume\n' >&2
  exit 2
fi

mkdir -p "$RUNNER_DIR"
printf 'stage\tstatus\n' > "$STATUS_FILE"
{
  printf 'log_group=%s\n' "$LOG_GROUP"
  printf 'gpus=%s\n' "$GPU_CSV"
  printf 'model_family=%s\n' "$MODEL_FAMILY"
  printf 'model_path=%s\n' "$MODEL_PATH"
  printf 'sequence=coldstart%s_then_eval%s\n' "$COLDSTART_MAX_SAMPLES" "$SKILL_MAX_SAMPLES"
  printf 'coldstart_backend=%s\n' "$COLDSTART_BACKEND"
  printf 'vllm_gpu_memory_utilization=%s\n' "$VLLM_GPU_MEMORY_UTILIZATION"
  printf 'vllm_max_num_seqs=%s\n' "$VLLM_MAX_NUM_SEQS"
  printf 'vllm_max_num_batched_tokens=%s\n' "$VLLM_MAX_NUM_BATCHED_TOKENS"
  printf 'required_gpu_count=%s\n' "$REQUIRED_GPU_COUNT"
  printf 'coldstart_dataset=%s\n' "$COLDSTART_DATASET_NAME"
  printf 'coldstart_max_samples=%s\n' "$COLDSTART_MAX_SAMPLES"
  printf 'base_dataset=%s\n' "$BASE_DATASET_NAME"
  printf 'base_max_samples=%s\n' "$BASE_MAX_SAMPLES"
  printf 'skill_dataset=%s\n' "$SKILL_DATASET_NAME"
  printf 'skill_max_samples=%s\n' "$SKILL_MAX_SAMPLES"
  printf 'combined_protocol=%s\n' "$COMBINED_PROTOCOL_NAME"
  printf 'skill_freeze_loaded_bank=false\n'
  printf 'coldstart_manifest=%s\n' "$COLDSTART_MANIFEST"
  printf 'base_manifest=%s\n' "$BASE_MANIFEST"
  printf 'skill_manifest=%s\n' "$SKILL_MANIFEST"
} | tee -a "$RUNNER_LOG"

trace_count() {
  local path="$1"
  if [[ -f "$path" ]]; then
    wc -l < "$path"
  else
    printf '0\n'
  fi
}

stage_mode() {
  local trace_path="$1"
  if [[ "$RESUME" == "1" && -f "$trace_path" ]]; then
    printf '%s\n' '--resume'
  else
    printf '%s\n' '--fresh'
  fi
}

skill_summary_is_complete() {
  local summary_path="$1"
  local test_summary_path="$2"
  python - \
    "$summary_path" \
    "$test_summary_path" \
    "$COMBINED_PROTOCOL_NAME" \
    "$((COLDSTART_MAX_SAMPLES + SKILL_MAX_SAMPLES))" \
    "$SKILL_MAX_SAMPLES" <<'PY'
import json
import sys
from pathlib import Path

summary_path, test_summary_path = map(Path, sys.argv[1:3])
protocol_name = sys.argv[3]
combined_count = int(sys.argv[4])
evaluation_count = int(sys.argv[5])

try:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    test_summary = json.loads(test_summary_path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    raise SystemExit(1)

is_complete = (
    (summary.get("combined_protocol") or {}).get("name") == protocol_name
    and int(summary.get("num_samples", 0)) == combined_count
    and int(test_summary.get("num_samples", 0)) == evaluation_count
    and (test_summary.get("transfer_stats") or {}).get("freeze_loaded_bank") is False
)
raise SystemExit(0 if is_complete else 1)
PY
}

run_coldstart() {
  local trace_path="$RUN_DIR/coldstart/traces.jsonl"
  local bank_path="$RUN_DIR/coldstart/skill_bank.yaml"
  local count mode
  count="$(trace_count "$trace_path")"
  if [[ "$count" == "$COLDSTART_MAX_SAMPLES" && -f "$bank_path" && -f "$RUN_DIR/coldstart/summary.json" ]]; then
    printf 'coldstart\tskipped_complete\n' | tee -a "$STATUS_FILE" "$RUNNER_LOG"
    return
  fi
  mode="$(stage_mode "$trace_path")"
  printf 'coldstart\trunning_%s\n' "${mode#--}" | tee -a "$STATUS_FILE" "$RUNNER_LOG"
  env \
    CONFIG="$COLDSTART_CONFIG" \
    LOG_GROUP="$LOG_GROUP" \
    EXPERIMENT_NAME=coldstart \
    MANIFEST_PATH="$COLDSTART_MANIFEST" \
    DATASET_NAME="$COLDSTART_DATASET_NAME" \
    MAX_SAMPLES="$COLDSTART_MAX_SAMPLES" \
    BACKEND="$COLDSTART_BACKEND" \
    MIN_VLLM_GPUS="$COLDSTART_MIN_VLLM_GPUS" \
    VLLM_GPU_MEMORY_UTILIZATION="$VLLM_GPU_MEMORY_UTILIZATION" \
    VLLM_MAX_NUM_SEQS="$VLLM_MAX_NUM_SEQS" \
    VLLM_MAX_NUM_BATCHED_TOKENS="$VLLM_MAX_NUM_BATCHED_TOKENS" \
    "$ROOT_DIR/scripts/skill.sh" \
    --gpus "$GPU_CSV" \
    "$mode" \
    --model-family "$MODEL_FAMILY" \
    --model-path "$MODEL_PATH"

  count="$(trace_count "$trace_path")"
  if [[ "$count" != "$COLDSTART_MAX_SAMPLES" || ! -f "$bank_path" ]]; then
    printf 'cold start incomplete: traces=%s bank=%s\n' "$count" "$bank_path" >&2
    exit 1
  fi
  printf 'coldstart\tcompleted\n' | tee -a "$STATUS_FILE" "$RUNNER_LOG"
}

run_base() {
  local trace_path="$RUN_DIR/base/traces.jsonl"
  local count mode
  count="$(trace_count "$trace_path")"
  if [[ "$count" == "$BASE_MAX_SAMPLES" && -f "$RUN_DIR/base/summary.json" ]]; then
    printf 'base\tskipped_complete\n' | tee -a "$STATUS_FILE" "$RUNNER_LOG"
    return
  fi
  mode="$(stage_mode "$trace_path")"
  printf 'base\trunning_%s\n' "${mode#--}" | tee -a "$STATUS_FILE" "$RUNNER_LOG"
  env \
    CONFIG="$EVAL_CONFIG" \
    LOG_GROUP="$LOG_GROUP" \
    EXPERIMENT_NAME=base \
    MANIFEST_PATH="$BASE_MANIFEST" \
    DATASET_NAME="$BASE_DATASET_NAME" \
    MAX_SAMPLES="$BASE_MAX_SAMPLES" \
    BACKEND=auto \
    VLLM_GPU_MEMORY_UTILIZATION="$VLLM_GPU_MEMORY_UTILIZATION" \
    VLLM_MAX_NUM_SEQS="$VLLM_MAX_NUM_SEQS" \
    VLLM_MAX_NUM_BATCHED_TOKENS="$VLLM_MAX_NUM_BATCHED_TOKENS" \
    "$ROOT_DIR/scripts/base.sh" \
    --gpus "$GPU_CSV" \
    "$mode" \
    --model-family "$MODEL_FAMILY" \
    --model-path "$MODEL_PATH"

  count="$(trace_count "$trace_path")"
  if [[ "$count" != "$BASE_MAX_SAMPLES" || ! -f "$RUN_DIR/base/summary.json" ]]; then
    printf 'base incomplete: traces=%s\n' "$count" >&2
    exit 1
  fi
  printf 'base\tcompleted\n' | tee -a "$STATUS_FILE" "$RUNNER_LOG"
}

run_skill() {
  local trace_path="$RUN_DIR/skill/traces.jsonl"
  local bank_path="$RUN_DIR/coldstart/skill_bank.yaml"
  local summary_path="$RUN_DIR/skill/summary.json"
  local test_summary_path="$RUN_DIR/skill/summary.test${SKILL_MAX_SAMPLES}.json"
  local count mode
  count="$(trace_count "$trace_path")"
  if [[ "$count" == "$SKILL_MAX_SAMPLES" && -f "$summary_path" && -f "$test_summary_path" ]] \
    && skill_summary_is_complete "$summary_path" "$test_summary_path"; then
    printf 'skill_unfrozen\tskipped_complete\n' | tee -a "$STATUS_FILE" "$RUNNER_LOG"
    return
  fi
  mode="$(stage_mode "$trace_path")"
  printf 'skill_unfrozen\trunning_%s\n' "${mode#--}" | tee -a "$STATUS_FILE" "$RUNNER_LOG"
  env \
    CONFIG="$EVAL_CONFIG" \
    LOG_GROUP="$LOG_GROUP" \
    EXPERIMENT_NAME=skill \
    MANIFEST_PATH="$SKILL_MANIFEST" \
    DATASET_NAME="$SKILL_DATASET_NAME" \
    MAX_SAMPLES="$SKILL_MAX_SAMPLES" \
    BACKEND=auto \
    INIT_SKILL_BANK_PATH="$bank_path" \
    FREEZE_LOADED_BANK=0 \
    VLLM_GPU_MEMORY_UTILIZATION="$VLLM_GPU_MEMORY_UTILIZATION" \
    VLLM_MAX_NUM_SEQS="$VLLM_MAX_NUM_SEQS" \
    VLLM_MAX_NUM_BATCHED_TOKENS="$VLLM_MAX_NUM_BATCHED_TOKENS" \
    "$ROOT_DIR/scripts/skill.sh" \
    --gpus "$GPU_CSV" \
    "$mode" \
    --model-family "$MODEL_FAMILY" \
    --model-path "$MODEL_PATH"

  count="$(trace_count "$trace_path")"
  if [[ "$count" != "$SKILL_MAX_SAMPLES" || ! -f "$summary_path" || ! -f "$test_summary_path" ]] \
    || ! skill_summary_is_complete "$summary_path" "$test_summary_path"; then
    printf 'skill incomplete: traces=%s\n' "$count" >&2
    exit 1
  fi
  printf 'skill_unfrozen\tcompleted\n' | tee -a "$STATUS_FILE" "$RUNNER_LOG"
}

run_coldstart
run_base
run_skill

python scripts/update_version_summary.py \
  --version-dir "$RUN_DIR" \
  --dataset-name "$BASE_DATASET_NAME" \
  --coldstart-count "$COLDSTART_MAX_SAMPLES" \
  --evaluation-count "$SKILL_MAX_SAMPLES" \
  --methods "$SUMMARY_METHODS" \
  >> "$RUNNER_LOG" 2>&1

{
  printf 'completed=true\n'
  printf 'output=%s\n' "$RUN_DIR"
  printf 'coldstart_traces=%s\n' "$(trace_count "$RUN_DIR/coldstart/traces.jsonl")"
  printf 'base_traces=%s\n' "$(trace_count "$RUN_DIR/base/traces.jsonl")"
  printf 'skill_traces=%s\n' "$(trace_count "$RUN_DIR/skill/traces.jsonl")"
} | tee -a "$RUNNER_LOG"
