#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${CONFIG:-configs/dataset2_visual.yaml}"
GPU_CSV="${GPU_CSV:-0,2}"
LOG_GROUP="${LOG_GROUP:-$(date +%Y%m%d)_dataset2_visual_qwen_v1}"
RESUME=0

COLDSTART_MANIFEST="dataset2_visual/vqarad_coldstart_100.json"
BASE_MANIFEST="dataset2_visual/vqarad_coldstart_100_eval_600.json"
SKILL_MANIFEST="dataset2_visual/vqarad_eval_600.json"
COLDSTART_DATASET_NAME="dataset2_visual_coldstart100"
BASE_DATASET_NAME="dataset2_visual"
SKILL_DATASET_NAME="dataset2_visual"
COLDSTART_MAX_SAMPLES=100
BASE_MAX_SAMPLES=700
SKILL_MAX_SAMPLES=600
COMBINED_PROTOCOL_NAME="coldstart100_plus_eval600"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.92}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-65536}"

MODEL_SPECS=(
  "qwen3vl4b|qwen3_vl|/data/zuoruifan/hf_cache/models--Qwen--Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct"
  "qwen3vl8b|qwen3_vl|/data/zuoruifan/hf_cache/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/Qwen3-VL-8B-Instruct"
  "qwen35_4b|qwen3_5|/data/zuoruifan/hf_cache/models--Qwen--Qwen3.5-4B/Qwen--Qwen3.5-4B/Qwen3.5-4B"
  "qwen35_9b|qwen3_5|/data/zuoruifan/hf_cache/models--Qwen--Qwen3.5-9B/Qwen--Qwen3.5-9B/Qwen--Qwen3.5-9B"
)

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
    --resume)
      RESUME=1
      shift
      ;;
    --fresh | --no-resume)
      RESUME=0
      shift
      ;;
    --log-group)
      LOG_GROUP="${2:?--log-group requires a directory name}"
      shift 2
      ;;
    --log-group=*)
      LOG_GROUP="${1#*=}"
      shift
      ;;
    -h | --help)
      cat <<'EOF'
Usage: scripts/run_dataset2_visual_qwen_all.sh [--gpus 0,2] [--fresh|--resume]

Runs four models sequentially on dataset2_visual:
  coldstart 100 -> Base 700 -> Skill eval 600

Models:
  qwen3vl4b, qwen3vl8b, qwen35_4b, qwen35_9b

Environment overrides:
  CONFIG, LOG_GROUP, VLLM_GPU_MEMORY_UTILIZATION
  VLLM_MAX_NUM_SEQS, VLLM_MAX_NUM_BATCHED_TOKENS
EOF
      exit 0
      ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CONFIG" ]]; then
  printf 'config file not found: %s\n' "$CONFIG" >&2
  exit 2
fi
for path in "$COLDSTART_MANIFEST" "$BASE_MANIFEST" "$SKILL_MANIFEST"; do
  if [[ ! -f "$path" ]]; then
    printf 'manifest not found: %s\n' "$path" >&2
    exit 2
  fi
done

IFS=',' read -r -a GPU_IDS <<< "$GPU_CSV"
if [[ ${#GPU_IDS[@]} -ne 2 ]]; then
  printf 'this temporary dataset2 runner requires exactly two GPUs: %s\n' "$GPU_CSV" >&2
  exit 2
fi
for gpu_id in "${GPU_IDS[@]}"; do
  if [[ ! "$gpu_id" =~ ^[0-9]+$ ]] || ! nvidia-smi -i "$gpu_id" >/dev/null 2>&1; then
    printf 'GPU index is unavailable: %s\n' "$gpu_id" >&2
    exit 2
  fi
done

for spec in "${MODEL_SPECS[@]}"; do
  IFS='|' read -r model_tag model_family model_path <<< "$spec"
  if [[ ! -d "$model_path" ]]; then
    printf 'model directory not found for %s: %s\n' "$model_tag" "$model_path" >&2
    exit 2
  fi
done

RUN_ROOT="$ROOT_DIR/logs/$LOG_GROUP"
RUNNER_DIR="$RUN_ROOT/runner"
RUNNER_LOG="$RUNNER_DIR/all_models.log"
mkdir -p "$RUNNER_DIR"
exec > >(tee -a "$RUNNER_LOG") 2>&1

{
  printf 'log_group=%s\n' "$LOG_GROUP"
  printf 'config=%s\n' "$CONFIG"
  printf 'gpus=%s\n' "$GPU_CSV"
  printf 'sequence=coldstart100_then_eval600\n'
  printf 'coldstart_manifest=%s\n' "$COLDSTART_MANIFEST"
  printf 'base_manifest=%s\n' "$BASE_MANIFEST"
  printf 'skill_manifest=%s\n' "$SKILL_MANIFEST"
  printf 'combined_protocol=%s\n' "$COMBINED_PROTOCOL_NAME"
  printf 'vllm_gpu_memory_utilization=%s\n' "$VLLM_GPU_MEMORY_UTILIZATION"
  printf 'vllm_max_num_seqs=%s\n' "$VLLM_MAX_NUM_SEQS"
  printf 'vllm_max_num_batched_tokens=%s\n' "$VLLM_MAX_NUM_BATCHED_TOKENS"
} > "$RUNNER_DIR/run_config.tsv"

if (( RESUME )); then
  STAGE_MODE=--resume
else
  STAGE_MODE=--fresh
fi

for spec in "${MODEL_SPECS[@]}"; do
  IFS='|' read -r model_tag model_family model_path <<< "$spec"
  model_log_group="$LOG_GROUP/$model_tag"
  printf '\n===== START %s (%s) =====\n' "$model_tag" "$model_family"
  printf 'model_path=%s\n' "$model_path"
  printf 'model_log_group=%s\n' "$model_log_group"

  env \
    CONFIG="$CONFIG" \
    COLDSTART_CONFIG="$CONFIG" \
    LOG_GROUP="$model_log_group" \
    MODEL_TAG="$model_tag" \
    COLDSTART_MANIFEST="$COLDSTART_MANIFEST" \
    COLDSTART_DATASET_NAME="$COLDSTART_DATASET_NAME" \
    COLDSTART_MAX_SAMPLES="$COLDSTART_MAX_SAMPLES" \
    BASE_MANIFEST="$BASE_MANIFEST" \
    BASE_DATASET_NAME="$BASE_DATASET_NAME" \
    BASE_MAX_SAMPLES="$BASE_MAX_SAMPLES" \
    SKILL_MANIFEST="$SKILL_MANIFEST" \
    SKILL_DATASET_NAME="$SKILL_DATASET_NAME" \
    SKILL_MAX_SAMPLES="$SKILL_MAX_SAMPLES" \
    COMBINED_PROTOCOL_NAME="$COMBINED_PROTOCOL_NAME" \
    SUMMARY_METHODS=base,skill \
    REQUIRED_GPU_COUNT=2 \
    MIN_VLLM_GPUS=2 \
    VLLM_GPU_MEMORY_UTILIZATION="$VLLM_GPU_MEMORY_UTILIZATION" \
    VLLM_MAX_NUM_SEQS="$VLLM_MAX_NUM_SEQS" \
    VLLM_MAX_NUM_BATCHED_TOKENS="$VLLM_MAX_NUM_BATCHED_TOKENS" \
    "$ROOT_DIR/scripts/run_qwen3vl4b_base_skill_unfrozen.sh" \
    --gpus "$GPU_CSV" \
    "$STAGE_MODE" \
    --model-family "$model_family" \
    --model-path "$model_path"

  printf '===== COMPLETE %s =====\n' "$model_tag"
done

printf '\nAll four dataset2_visual model runs completed. Results: %s\n' "$RUN_ROOT"
