#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CONDA_ENV="${CONDA_ENV:-skill_vllm}"
CONFIG="${CONFIG:-configs/visual_open.yaml}"
GPU_INDEX="${GPU_INDEX:-4,7}"
BACKEND="${BACKEND:-auto}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
SEED="${SEED:-7}"
MIN_DELTA="${MIN_DELTA:-0.04}"
RUN_TAG="${RUN_TAG:-visual_open_v1}"
METHODS="${METHODS:-base base_sc4 skill grpo our}"
TARGET_METHOD="${TARGET_METHOD:-our}"
TORCH_DEVICE_MAP="${TORCH_DEVICE_MAP:-}"
INIT_SKILL_BANK_PATH="${INIT_SKILL_BANK_PATH:-}"
FREEZE_LOADED_BANK="${FREEZE_LOADED_BANK:-}"
RESUME="${RESUME:-0}"
STOP_ON_FAILURE="${STOP_ON_FAILURE:-1}"
VLLM_DEVICE_IDS="${VLLM_DEVICE_IDS:-}"
HF_DEVICE_IDS="${HF_DEVICE_IDS:-}"

declare -a CLI_METHODS=()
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
      RESUME=0
      shift
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    -h | --help)
      printf 'Usage: main.sh [--gpus 4,7] [--resume|--fresh] [base base_sc4 skill grpo our]\n'
      exit 0
      ;;
    *)
      CLI_METHODS+=("$1")
      shift
      ;;
  esac
done
if [[ ${#CLI_METHODS[@]} -gt 0 ]]; then
  METHODS="${CLI_METHODS[*]}"
fi

LOG_ROOT="$ROOT_DIR/logs"
STARTUP_LOG="$LOG_ROOT/main_startup.log"

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$ROOT_DIR/.cache/vllm}"

if ! command -v conda >/dev/null 2>&1; then
  printf 'conda was not found in PATH\n' | tee "$STARTUP_LOG"
  exit 1
fi

if ! conda env list | awk '{print $1}' | grep -Fxq "$CONDA_ENV"; then
  printf 'conda environment not found: %s\n' "$CONDA_ENV" | tee "$STARTUP_LOG"
  exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
  printf 'config file not found: %s\n' "$CONFIG" | tee "$STARTUP_LOG"
  exit 1
fi

read -r CONFIG_LOG_MARK CONFIG_LOG_GROUP <<< "$(python - "$CONFIG" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    config = yaml.safe_load(handle) or {}
runtime = config.get("runtime") or {}
print(runtime.get("log_mark") or "v1", runtime.get("log_group") or "")
PY
)"
if [[ "$RESUME" == "1" ]]; then
  if [[ -z "$CONFIG_LOG_GROUP" && -z "${LOG_GROUP:-}" ]]; then
    printf 'resume requires runtime.log_group in %s\n' "$CONFIG" | tee "$ROOT_DIR/logs/main_resume_error.log"
    exit 2
  fi
  LOG_GROUP="${LOG_GROUP:-$CONFIG_LOG_GROUP}"
else
  LOG_GROUP="${LOG_GROUP:-${CONFIG_LOG_GROUP:-$(date +%Y%m%d)_${CONFIG_LOG_MARK}}}"
fi

RUNNER_DIR="$LOG_ROOT/$LOG_GROUP/runner"
STATUS_FILE="$RUNNER_DIR/status.tsv"
mkdir -p "$RUNNER_DIR"
printf '%s\n' "$$" > "$RUNNER_DIR/main.pid"

IFS=',' read -r -a GPU_IDS <<< "$GPU_INDEX"
if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  printf 'GPU_INDEX did not contain any GPU ids\n' | tee "$RUNNER_DIR/main.log"
  exit 1
fi
for gpu_id in "${GPU_IDS[@]}"; do
  if [[ ! "$gpu_id" =~ ^[0-9]+$ ]] || ! nvidia-smi -i "$gpu_id" >/dev/null 2>&1; then
    printf 'GPU index is unavailable: %s\n' "$gpu_id" | tee "$RUNNER_DIR/main.log"
    exit 1
  fi
done

if [[ -n "$MAX_SAMPLES" && ! "$MAX_SAMPLES" =~ ^[1-9][0-9]*$ ]]; then
  printf 'MAX_SAMPLES must be a positive integer: %s\n' "$MAX_SAMPLES" | tee "$RUNNER_DIR/main.log"
  exit 1
fi

printf 'method\tstatus\texit_code\texperiment\n' > "$STATUS_FILE"
{
  printf 'run_tag=%s\n' "$RUN_TAG"
  printf 'conda_env=%s\n' "$CONDA_ENV"
  printf 'config=%s\n' "$CONFIG"
  printf 'gpu_index=%s\n' "$GPU_INDEX"
  printf 'backend=%s\n' "$BACKEND"
  printf 'max_samples=%s\n' "$MAX_SAMPLES"
  printf 'seed=%s\n' "$SEED"
  printf 'methods=%s\n' "$METHODS"
  printf 'log_group=%s\n' "$LOG_GROUP"
  printf 'target_method=%s\n' "$TARGET_METHOD"
  printf 'torch_device_map=%s\n' "${TORCH_DEVICE_MAP:-config-default}"
  printf 'init_skill_bank_path=%s\n' "${INIT_SKILL_BANK_PATH:-none}"
  printf 'freeze_loaded_bank=%s\n' "${FREEZE_LOADED_BANK:-method-default}"
  printf 'scheduling=sequential_all_methods\n'
  printf 'resume=%s\n' "$RESUME"
  printf 'stop_on_failure=%s\n' "$STOP_ON_FAILURE"
  printf 'execution_policy=base/base_sc4/skill:two-gpu-vllm-tp; grpo/our:auto-split; all-methods:strictly-sequential\n'
  nvidia-smi -i "$GPU_INDEX" --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader
  conda run -n "$CONDA_ENV" python -V
} | tee -a "$RUNNER_DIR/main.log"

declare -a SUMMARY_PATHS=()
FAILED=0

run_method() {
  local method="$1"
  local method_gpu_index="$2"
  local method_backend="$3"
  local experiment="$method"
  if [[ "$method" == "base_sc4" ]]; then
    experiment="bs4"
  fi
  local method_log="$RUNNER_DIR/${method}.log"
  local summary_path="$LOG_ROOT/$LOG_GROUP/$experiment/summary.json"
  local exit_code
  local status
  local method_script="$ROOT_DIR/scripts/${method}.sh"
  if [[ ! -x "$method_script" ]]; then
    printf 'method launcher is missing or not executable: %s\n' "$method_script" | tee -a "$RUNNER_DIR/main.log"
    return 2
  fi

  printf '%s\t%s\t%s\t%s\n' "$method" "running" "-" "$experiment" >> "$STATUS_FILE"
  printf '\n[%s] starting %s -> %s gpu=%s backend=%s\n' \
    "$(date --iso-8601=seconds)" "$method" "$experiment" "$method_gpu_index" "$method_backend" \
    | tee -a "$RUNNER_DIR/main.log"

  env \
    CONFIG="$CONFIG" \
    BACKEND="$method_backend" \
    GPU_INDEX="$method_gpu_index" \
    MAX_SAMPLES="$MAX_SAMPLES" \
    SEED="$SEED" \
    RUN_TAG="$RUN_TAG" \
    LOG_GROUP="$LOG_GROUP" \
    EXPERIMENT_NAME="$experiment" \
    RESUME="$RESUME" \
    VLLM_ENV="$CONDA_ENV" \
    HF_ENV="${HF_ENV:-skill}" \
    INIT_SKILL_BANK_PATH="$INIT_SKILL_BANK_PATH" \
    FREEZE_LOADED_BANK="$FREEZE_LOADED_BANK" \
    TORCH_DEVICE_MAP="$TORCH_DEVICE_MAP" \
    VLLM_DEVICE_IDS="$VLLM_DEVICE_IDS" \
    HF_DEVICE_IDS="$HF_DEVICE_IDS" \
    "$method_script" \
    2>&1 | tee "$method_log"
  exit_code=${PIPESTATUS[0]}

  if [[ $exit_code -eq 0 && -f "$summary_path" ]]; then
    status="completed"
  else
    status="failed"
  fi
  printf '%s\t%s\t%s\t%s\n' "$method" "$status" "$exit_code" "$experiment" >> "$STATUS_FILE"
  printf '[%s] finished %s status=%s exit=%s\n' "$(date --iso-8601=seconds)" "$method" "$status" "$exit_code" | tee -a "$RUNNER_DIR/main.log"
  return "$exit_code"
}

declare -a ORDERED_METHOD_LIST=()
for method in $METHODS; do
  case "$method" in
    base | base_sc4 | skill | grpo | our) ;;
    *)
      printf 'unsupported main.sh method: %s\n' "$method" | tee -a "$RUNNER_DIR/main.log"
      exit 2
      ;;
  esac
  ORDERED_METHOD_LIST+=("$method")
  experiment="$method"
  if [[ "$method" == "base_sc4" ]]; then
    experiment="bs4"
  fi
  SUMMARY_PATHS+=("$LOG_ROOT/$LOG_GROUP/$experiment/summary.json")
done

# Every experiment owns the full requested GPU set and exits before the next
# method starts. vLLM still batches candidates internally.
for method in "${ORDERED_METHOD_LIST[@]}"; do
  if ! run_method "$method" "$GPU_INDEX" "$BACKEND"; then
    FAILED=1
    if [[ "$STOP_ON_FAILURE" == "1" ]]; then
      printf 'Stopping the sequence after failed method: %s\n' "$method" | tee -a "$RUNNER_DIR/main.log"
      break
    fi
  fi
done

EXISTING_SUMMARIES=()
for summary_path in "${SUMMARY_PATHS[@]}"; do
  if [[ -f "$summary_path" ]]; then
    EXISTING_SUMMARIES+=("$summary_path")
  fi
done

if [[ ${#EXISTING_SUMMARIES[@]} -gt 0 ]]; then
  conda run --no-capture-output -n "$CONDA_ENV" python scripts/compare_experiment_summaries.py \
    "${EXISTING_SUMMARIES[@]}" | tee "$RUNNER_DIR/comparison.txt"
fi

base_summary="$LOG_ROOT/$LOG_GROUP/base/summary.json"
target_experiment="$TARGET_METHOD"
if [[ "$TARGET_METHOD" == "base_sc4" ]]; then
  target_experiment="bs4"
fi
target_summary="$LOG_ROOT/$LOG_GROUP/$target_experiment/summary.json"
if [[ -f "$base_summary" && -f "$target_summary" ]]; then
  conda run --no-capture-output -n "$CONDA_ENV" python scripts/check_target.py \
    "$base_summary" "$target_summary" \
    --min-delta "$MIN_DELTA" \
    --output "$RUNNER_DIR/target_check.json" \
    2>&1 | tee "$RUNNER_DIR/target_check.log"
  target_exit=${PIPESTATUS[0]}
  if [[ $target_exit -ne 0 ]]; then
    FAILED=1
  fi
fi

python scripts/update_version_summary.py \
  --version-dir "$LOG_ROOT/$LOG_GROUP" \
  >> "$LOG_ROOT/$LOG_GROUP/summary_update.log" 2>&1 || true

printf '\nAll requested methods finished. Logs: %s\n' "$RUNNER_DIR" | tee -a "$RUNNER_DIR/main.log"
exit "$FAILED"
