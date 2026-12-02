#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONDA_ENV="${CONDA_ENV:-skill}"
CONFIG="${CONFIG:-configs/slake_1000_test.yaml}"
GPU_INDEX="${GPU_INDEX:-7}"
BACKEND="${BACKEND:-hf_multimodal}"
MAX_SAMPLES="${MAX_SAMPLES:-1000}"
SEED="${SEED:-7}"
RUN_TAG="${RUN_TAG:-slake1000_cuda7_full_seed7_20260711}"
METHODS="${METHODS:-skill grpo dual_uncoupled}"
LOG_GROUP="${LOG_GROUP:?LOG_GROUP must name the existing date+mark folder, for example 20260715_visual_open_v1}"

RUNNER_DIR="$ROOT_DIR/logs/runner/$RUN_TAG"
STAMP="$(date +%Y%m%d_%H%M%S)"
RESUME_LOG="$RUNNER_DIR/resume_${STAMP}.log"
STATUS_FILE="$RUNNER_DIR/resume_status_${STAMP}.tsv"

mkdir -p "$RUNNER_DIR"
printf '%s\n' "$$" > "$RUNNER_DIR/resume.pid"

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

printf 'method\tstatus\texit_code\texperiment\n' > "$STATUS_FILE"
{
  printf 'resume_started=%s\n' "$(date --iso-8601=seconds)"
  printf 'run_tag=%s\n' "$RUN_TAG"
  printf 'conda_env=%s\n' "$CONDA_ENV"
  printf 'config=%s\n' "$CONFIG"
  printf 'gpu_index=%s\n' "$GPU_INDEX"
  printf 'backend=%s\n' "$BACKEND"
  printf 'max_samples=%s\n' "$MAX_SAMPLES"
  printf 'seed=%s\n' "$SEED"
  printf 'methods=%s\n' "$METHODS"
  printf 'log_group=%s\n' "$LOG_GROUP"
  printf 'resume=true\n'
  nvidia-smi -i "$GPU_INDEX" --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader
} | tee "$RESUME_LOG"

FAILED=0
for method in $METHODS; do
  experiment="$method"
  method_log="$RUNNER_DIR/${method}.resume_${STAMP}.log"
  summary_path="$ROOT_DIR/logs/$LOG_GROUP/$experiment/summary.json"

  printf '%s\t%s\t%s\t%s\n' "$method" "running" "-" "$experiment" >> "$STATUS_FILE"
  printf '\n[%s] resume starting %s -> %s\n' "$(date --iso-8601=seconds)" "$method" "$experiment" | tee -a "$RESUME_LOG"

  conda run --no-capture-output -n "$CONDA_ENV" python scripts/run_experiment.py \
    --config "$CONFIG" \
    --backend "$BACKEND" \
    --method "$method" \
    --max-samples "$MAX_SAMPLES" \
    --seed "$SEED" \
    --cuda-visible-devices "$GPU_INDEX" \
    --experiment-name "$experiment" \
    --log-group "$LOG_GROUP" \
    --resume \
    2>&1 | tee "$method_log"
  exit_code=${PIPESTATUS[0]}

  if [[ $exit_code -eq 0 && -f "$summary_path" ]]; then
    status="completed"
  else
    status="failed"
    FAILED=1
  fi
  printf '%s\t%s\t%s\t%s\n' "$method" "$status" "$exit_code" "$experiment" >> "$STATUS_FILE"
  printf '[%s] resume finished %s status=%s exit=%s\n' "$(date --iso-8601=seconds)" "$method" "$status" "$exit_code" | tee -a "$RESUME_LOG"
done

SUMMARY_PATHS=()
for method in base base_sc4 skill grpo dual_uncoupled dual; do
  summary_path="$ROOT_DIR/logs/$LOG_GROUP/$method/summary.json"
  if [[ -f "$summary_path" ]]; then
    SUMMARY_PATHS+=("$summary_path")
  fi
done

if [[ ${#SUMMARY_PATHS[@]} -gt 0 ]]; then
  conda run --no-capture-output -n "$CONDA_ENV" python scripts/compare_experiment_summaries.py \
    "${SUMMARY_PATHS[@]}" | tee "$RUNNER_DIR/resume_comparison_${STAMP}.txt"
fi

printf '\nResume requested methods finished. status=%s time=%s\n' "$FAILED" "$(date --iso-8601=seconds)" | tee -a "$RESUME_LOG"
exit "$FAILED"
