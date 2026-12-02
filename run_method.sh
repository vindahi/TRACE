#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

METHOD="${METHOD:?METHOD must be set by a method-specific wrapper}"
CONFIG="${CONFIG:-configs/visual_open.yaml}"
BACKEND="${BACKEND:-auto}"
GPU_INDEX="${GPU_INDEX:-${CUDA_VISIBLE_DEVICES:-7}}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
SEED="${SEED:-7}"
if [[ "$METHOD" == "base_sc4" ]]; then
  DEFAULT_EXPERIMENT_NAME="bs4"
else
  DEFAULT_EXPERIMENT_NAME="$METHOD"
fi
EXPERIMENT_NAME="${EXPERIMENT_NAME:-$DEFAULT_EXPERIMENT_NAME}"
RESUME_MODE="${RESUME:-}"
MANIFEST_PATH="${MANIFEST_PATH:-}"
DATASET_NAME="${DATASET_NAME:-}"
VLLM_ENV="${VLLM_ENV:-skill_vllm}"
HF_ENV="${HF_ENV:-skill}"
INIT_SKILL_BANK_PATH="${INIT_SKILL_BANK_PATH:-}"
FREEZE_LOADED_BANK="${FREEZE_LOADED_BANK:-}"
TORCH_DEVICE_MAP="${TORCH_DEVICE_MAP:-}"
VLLM_DEVICE_IDS="${VLLM_DEVICE_IDS:-}"
HF_DEVICE_IDS="${HF_DEVICE_IDS:-}"
PLAN_ONLY="${PLAN_ONLY:-0}"
MIN_VLLM_GPUS="${MIN_VLLM_GPUS:-0}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-}"

declare -a FORWARD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)
      GPU_INDEX="${2:?--gpus requires a comma-separated GPU list}"
      shift 2
      ;;
    --gpus=*)
      GPU_INDEX="${1#*=}"
      shift
      ;;
    --fresh | --no-resume)
      RESUME_MODE=0
      shift
      ;;
    --resume)
      RESUME_MODE=1
      shift
      ;;
    --plan-only)
      PLAN_ONLY=1
      shift
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ! -f "$CONFIG" ]]; then
  printf 'config file not found: %s\n' "$CONFIG" >&2
  exit 2
fi
if [[ "$CONFIG" == "configs/visual_open.yaml" ]]; then
  if [[ -z "$MAX_SAMPLES" ]]; then
    case "$METHOD" in
      base | base_sc4 | grpo) MAX_SAMPLES=1000 ;;
      skill | our) MAX_SAMPLES=800 ;;
    esac
  fi
  if [[ -z "$MANIFEST_PATH" ]]; then
    case "$METHOD" in
      # Base 与 Skill 的完整曲线统一采用 cold-start 200 在前、eval 800 在后的顺序。
      base) MANIFEST_PATH="dataset_visual_open_1000/slake_coldstart_200_eval_800.json" ;;
      base_sc4 | grpo) MANIFEST_PATH="dataset_visual_open_1000/slake_1000.json" ;;
      skill | our) MANIFEST_PATH="dataset_visual_open_1000/slake_eval_800.json" ;;
    esac
  fi
  if [[ -z "$DATASET_NAME" ]]; then
    case "$METHOD" in
      base | base_sc4 | grpo) DATASET_NAME="dataset_visual_open_1000" ;;
      skill | our) DATASET_NAME="dataset_visual_open_800" ;;
    esac
  fi
  if [[ "$METHOD" == "base" || "$METHOD" == "skill" ]]; then
    # Inference-only runs own both requested GPUs. Keep GRPO/Our on their
    # lower-memory settings because they also need a separate HF trainer.
    VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.92}"
    VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"
    VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-65536}"
  fi
fi
if [[ -n "$MAX_SAMPLES" && ! "$MAX_SAMPLES" =~ ^[1-9][0-9]*$ ]]; then
  printf 'MAX_SAMPLES must be a positive integer: %s\n' "$MAX_SAMPLES" >&2
  exit 2
fi
if [[ -n "$FREEZE_LOADED_BANK" && "$FREEZE_LOADED_BANK" != "0" && "$FREEZE_LOADED_BANK" != "1" ]]; then
  printf 'FREEZE_LOADED_BANK must be empty, 0, or 1: %s\n' "$FREEZE_LOADED_BANK" >&2
  exit 2
fi

IFS=',' read -r -a REQUESTED_GPUS <<< "$GPU_INDEX"
if [[ ${#REQUESTED_GPUS[@]} -eq 0 ]]; then
  printf 'no GPU was specified\n' >&2
  exit 2
fi
for gpu_id in "${REQUESTED_GPUS[@]}"; do
  if [[ ! "$gpu_id" =~ ^[0-9]+$ ]] || ! nvidia-smi -i "$gpu_id" >/dev/null 2>&1; then
    printf 'GPU index is unavailable: %s\n' "$gpu_id" >&2
    exit 2
  fi
done

if ! conda env list | awk '{print $1}' | grep -Fxq "$VLLM_ENV"; then
  printf 'vLLM planner environment not found: %s\n' "$VLLM_ENV" >&2
  exit 2
fi

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-30}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$ROOT_DIR/.cache/vllm}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$ROOT_DIR/data/raw/hf_home}"

declare -a COMMON_ARGS=(
  --config "$CONFIG"
  --backend "$BACKEND"
  --method "$METHOD"
  --seed "$SEED"
  --cuda-visible-devices "$GPU_INDEX"
  --experiment-name "$EXPERIMENT_NAME"
)
if [[ -n "$MAX_SAMPLES" ]]; then
  COMMON_ARGS+=(--max-samples "$MAX_SAMPLES")
fi
if [[ -n "$MANIFEST_PATH" ]]; then
  COMMON_ARGS+=(--manifest-path "$MANIFEST_PATH")
fi
if [[ -n "$DATASET_NAME" ]]; then
  COMMON_ARGS+=(--dataset-name "$DATASET_NAME")
fi
if [[ -n "$VLLM_GPU_MEMORY_UTILIZATION" ]]; then
  COMMON_ARGS+=(--vllm-gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION")
fi
if [[ -n "$VLLM_MAX_NUM_SEQS" ]]; then
  COMMON_ARGS+=(--vllm-max-num-seqs "$VLLM_MAX_NUM_SEQS")
fi
if [[ -n "$VLLM_MAX_NUM_BATCHED_TOKENS" ]]; then
  COMMON_ARGS+=(--vllm-max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS")
fi
LOG_GROUP_FROM_ENV=0
if [[ "$RESUME_MODE" == "1" ]]; then
  COMMON_ARGS+=(--resume)
elif [[ "$RESUME_MODE" == "0" ]]; then
  COMMON_ARGS+=(--no-resume)
fi
if [[ -n "$TORCH_DEVICE_MAP" ]]; then
  COMMON_ARGS+=(--torch-device-map "$TORCH_DEVICE_MAP")
fi
if [[ -n "$VLLM_DEVICE_IDS" ]]; then
  COMMON_ARGS+=(--vllm-device-ids "$VLLM_DEVICE_IDS")
fi
if [[ -n "$HF_DEVICE_IDS" ]]; then
  COMMON_ARGS+=(--hf-device-ids "$HF_DEVICE_IDS")
fi
if [[ -n "${LOG_GROUP:-}" ]]; then
  COMMON_ARGS+=(--log-group "$LOG_GROUP")
  LOG_GROUP_FROM_ENV=1
fi
if [[ -n "$INIT_SKILL_BANK_PATH" ]]; then
  if [[ ! -f "$INIT_SKILL_BANK_PATH" ]]; then
    printf 'initial skill bank not found: %s\n' "$INIT_SKILL_BANK_PATH" >&2
    exit 2
  fi
  COMMON_ARGS+=(--init-skill-bank-path "$INIT_SKILL_BANK_PATH")
fi
if [[ "$FREEZE_LOADED_BANK" == "1" ]]; then
  COMMON_ARGS+=(--freeze-loaded-bank)
elif [[ "$FREEZE_LOADED_BANK" == "0" ]]; then
  COMMON_ARGS+=(--unfreeze-loaded-bank)
fi

PLAN_JSON="$(conda run -n "$VLLM_ENV" python scripts/run_experiment.py \
  "${COMMON_ARGS[@]}" "${FORWARD_ARGS[@]}" --print-execution-plan)"
read -r RESOLVED_BACKEND RESOLVED_VLLM_GPU_COUNT RESOLVED_VLLM_TP_SIZE RESOLVED_RESUME RESOLVED_FREEZE_LOADED_BANK <<< "$(python -c '
import json, sys
plan = json.load(sys.stdin)
print(
    plan["resolved_backend"],
    len(plan.get("vllm_device_ids") or []),
    plan.get("vllm_tensor_parallel_size") or 0,
    int(bool(plan.get("resume"))),
    int(bool(plan.get("freeze_loaded_bank"))),
)
' <<< "$PLAN_JSON")"
OUTPUT_DIR="$(python -c 'import json, sys; print(json.load(sys.stdin)["output_dir"])' <<< "$PLAN_JSON")"
LOG_GROUP="$(python -c 'import json, sys; print(json.load(sys.stdin)["log_group"])' <<< "$PLAN_JSON")"
if (( LOG_GROUP_FROM_ENV == 0 )); then
  COMMON_ARGS+=(--log-group "$LOG_GROUP")
fi
if [[ ! "$MIN_VLLM_GPUS" =~ ^[0-9]+$ ]]; then
  printf 'MIN_VLLM_GPUS must be a non-negative integer: %s\n' "$MIN_VLLM_GPUS" >&2
  exit 2
fi
if (( MIN_VLLM_GPUS > 0 )); then
  if [[ "$RESOLVED_BACKEND" != "vllm_hybrid" ]] || (( RESOLVED_VLLM_GPU_COUNT < MIN_VLLM_GPUS )); then
    printf 'method %s requires at least %s vLLM GPUs, but the plan resolved backend=%s vllm_gpus=%s\n' \
      "$METHOD" "$MIN_VLLM_GPUS" "$RESOLVED_BACKEND" "$RESOLVED_VLLM_GPU_COUNT" >&2
    printf '%s\n' "$PLAN_JSON" >&2
    exit 2
  fi
fi

if [[ -n "${METHOD_CONDA_ENV:-}" ]]; then
  SELECTED_ENV="$METHOD_CONDA_ENV"
elif [[ "$RESOLVED_BACKEND" == "vllm_hybrid" ]]; then
  SELECTED_ENV="$VLLM_ENV"
else
  SELECTED_ENV="$HF_ENV"
fi
if ! conda env list | awk '{print $1}' | grep -Fxq "$SELECTED_ENV"; then
  printf 'selected conda environment not found: %s\n' "$SELECTED_ENV" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
printf '%s\n' "$$" > "$OUTPUT_DIR/launcher.pid"
printf '%s\n' "$PLAN_JSON" > "$OUTPUT_DIR/execution_plan.preview.json"
{
  printf 'method=%s\n' "$METHOD"
  printf 'experiment=%s\n' "$EXPERIMENT_NAME"
  printf 'gpus=%s\n' "$GPU_INDEX"
  printf 'requested_backend=%s\n' "$BACKEND"
  printf 'resolved_backend=%s\n' "$RESOLVED_BACKEND"
  printf 'vllm_gpu_count=%s\n' "$RESOLVED_VLLM_GPU_COUNT"
  printf 'vllm_tensor_parallel_size=%s\n' "$RESOLVED_VLLM_TP_SIZE"
  printf 'conda_env=%s\n' "$SELECTED_ENV"
  printf 'log_group=%s\n' "$LOG_GROUP"
  printf 'resume=%s\n' "$RESOLVED_RESUME"
  printf 'dataset_name=%s\n' "${DATASET_NAME:-config-default}"
  printf 'manifest=%s\n' "${MANIFEST_PATH:-config-default}"
  printf 'vllm_gpu_memory_utilization=%s\n' "${VLLM_GPU_MEMORY_UTILIZATION:-config-default}"
  printf 'vllm_max_num_seqs=%s\n' "${VLLM_MAX_NUM_SEQS:-config-default}"
  printf 'vllm_max_num_batched_tokens=%s\n' "${VLLM_MAX_NUM_BATCHED_TOKENS:-config-default}"
  printf 'init_skill_bank=%s\n' "${INIT_SKILL_BANK_PATH:-none}"
  printf 'freeze_loaded_bank=%s\n' "$RESOLVED_FREEZE_LOADED_BANK"
  printf 'output=%s\n' "$OUTPUT_DIR"
} | tee -a "$OUTPUT_DIR/launcher.log"

if [[ "$PLAN_ONLY" == "1" ]]; then
  exit 0
fi

# These are launcher controls, not vLLM runtime variables. Avoid vLLM's
# unknown-environment-variable warnings in worker processes.
unset VLLM_ENV VLLM_DEVICE_IDS HF_DEVICE_IDS

set +e
conda run --no-capture-output -n "$SELECTED_ENV" python scripts/run_experiment.py \
  "${COMMON_ARGS[@]}" \
  "${FORWARD_ARGS[@]}" \
  2>&1 | tee -a "$OUTPUT_DIR/launcher.log"
exit_code=${PIPESTATUS[0]}
set -e
printf 'exit_code=%s finished_at=%s\n' "$exit_code" "$(date --iso-8601=seconds)" \
  | tee -a "$OUTPUT_DIR/launcher.log"

if [[ -d "$ROOT_DIR/logs/$LOG_GROUP" ]]; then
  if [[ "$METHOD" == "skill" || "$METHOD" == "our" ]]; then
    if [[ -f "$ROOT_DIR/logs/$LOG_GROUP/coldstart/traces.jsonl" && -f "$OUTPUT_DIR/traces.jsonl" ]]; then
      python scripts/combine_coldstart_eval.py \
        --version-dir "$ROOT_DIR/logs/$LOG_GROUP" \
        --method "$METHOD" \
        --ordered-manifest "${BASE_MANIFEST:-dataset_visual_open_1000/slake_coldstart_200_eval_800.json}" \
        --coldstart-count "${COLDSTART_MAX_SAMPLES:-200}" \
        --evaluation-count "${SKILL_MAX_SAMPLES:-800}" \
        --protocol-name "${COMBINED_PROTOCOL_NAME:-coldstart200_plus_eval800}" \
        --dataset-name "${SKILL_DATASET_NAME:-dataset_visual_open_800}" \
        >> "$ROOT_DIR/logs/$LOG_GROUP/summary_update.log" 2>&1 || true
    fi
  fi
  python scripts/update_version_summary.py \
    --version-dir "$ROOT_DIR/logs/$LOG_GROUP" \
    --dataset-name "${BASE_DATASET_NAME:-dataset_visual_open_1000}" \
    --coldstart-count "${COLDSTART_MAX_SAMPLES:-200}" \
    --evaluation-count "${SKILL_MAX_SAMPLES:-800}" \
    --methods "${SUMMARY_METHODS:-base,bs4,skill,grpo,our}" \
    >> "$ROOT_DIR/logs/$LOG_GROUP/summary_update.log" 2>&1 || true
fi
exit "$exit_code"
