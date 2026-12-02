#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GPU_CSV="${GPU_CSV:-0,2}"
GPU_MEMORY_THRESHOLD_PERCENT="${GPU_MEMORY_THRESHOLD_PERCENT:-10}"
POLL_INTERVAL_SECONDS="${POLL_INTERVAL_SECONDS:-60}"
START_DELAY_SECONDS="${START_DELAY_SECONDS:-60}"
LOG_GROUP="${LOG_GROUP:-20260716_visual_open_qwen3vl4b_v1}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/visual_open.yaml}"
COLDSTART_CONFIG="${COLDSTART_CONFIG:-configs/slake_datasetnew_coldstart200_skill_cuda47.yaml}"

IFS=',' read -r -a GPU_IDS <<< "$GPU_CSV"
if [[ ${#GPU_IDS[@]} -ne 2 ]]; then
  printf 'GPU_CSV must contain exactly two GPU ids: %s\n' "$GPU_CSV" >&2
  exit 2
fi

for gpu_id in "${GPU_IDS[@]}"; do
  if [[ ! "$gpu_id" =~ ^[0-9]+$ ]] || ! nvidia-smi -i "$gpu_id" >/dev/null 2>&1; then
    printf 'GPU index is unavailable: %s\n' "$gpu_id" >&2
    exit 2
  fi
done

RUN_DIR="$ROOT_DIR/logs/$LOG_GROUP"
WATCH_LOG="$RUN_DIR/idle_launcher.log"
mkdir -p "$RUN_DIR"

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$WATCH_LOG"
}

all_gpus_below_threshold() {
  local gpu_id memory_line used_mib total_mib percent state
  local all_below=0

  for gpu_id in "${GPU_IDS[@]}"; do
    if ! memory_line="$(
      nvidia-smi -i "$gpu_id" \
        --query-gpu=memory.used,memory.total \
        --format=csv,noheader,nounits
    )"; then
      log "GPU $gpu_id memory query failed; treating it as busy"
      all_below=1
      continue
    fi

    IFS=',' read -r used_mib total_mib <<< "$memory_line"
    used_mib="${used_mib//[[:space:]]/}"
    total_mib="${total_mib//[[:space:]]/}"
    percent="$(
      awk -v used="$used_mib" -v total="$total_mib" \
        'BEGIN { printf "%.2f", (total > 0 ? used * 100 / total : 100) }'
    )"

    if awk -v used="$used_mib" -v total="$total_mib" \
      -v threshold="$GPU_MEMORY_THRESHOLD_PERCENT" \
      'BEGIN { exit !(total > 0 && used * 100 / total < threshold) }'; then
      state="ready"
    else
      state="busy"
      all_below=1
    fi
    log "GPU $gpu_id memory=${used_mib}/${total_mib} MiB (${percent}%) state=$state"
  done

  return "$all_below"
}

log "waiting for every GPU in [$GPU_CSV] to use less than ${GPU_MEMORY_THRESHOLD_PERCENT}% memory"
log "poll interval=${POLL_INTERVAL_SECONDS}s; start delay=${START_DELAY_SECONDS}s; log_group=$LOG_GROUP"

while true; do
  if all_gpus_below_threshold; then
    log "both GPUs are below the threshold; delaying start for ${START_DELAY_SECONDS}s"
    sleep "$START_DELAY_SECONDS"
    if all_gpus_below_threshold; then
      log "both GPUs are still below the threshold after the delay; starting experiments"
      break
    fi
    log "a GPU became busy during the delay; returning to polling"
  else
    log "at least one GPU is not ready; checking again in ${POLL_INTERVAL_SECONDS}s"
  fi
  sleep "$POLL_INTERVAL_SECONDS"
done

COLDSTART_DIR="$RUN_DIR/coldstart"
COLDSTART_BANK="$COLDSTART_DIR/skill_bank.yaml"
COLDSTART_SUMMARY="$COLDSTART_DIR/summary.json"

if [[ -f "$COLDSTART_BANK" && -f "$COLDSTART_SUMMARY" ]]; then
  log "completed cold-start bank already exists; skipping cold start"
else
  declare -a COLDSTART_MODE=(--fresh)
  if [[ -f "$COLDSTART_DIR/traces.jsonl" ]]; then
    COLDSTART_MODE=(--resume)
    log "partial cold start found; resuming it before the four requested methods"
  else
    log "cold-start bank is missing; generating it before the four requested methods"
  fi

  env \
    CONFIG="$COLDSTART_CONFIG" \
    BACKEND=hf_multimodal \
    MIN_VLLM_GPUS=0 \
    EXPERIMENT_NAME=coldstart \
    LOG_GROUP="$LOG_GROUP" \
    "$ROOT_DIR/scripts/skill.sh" \
    --gpus "$GPU_CSV" \
    "${COLDSTART_MODE[@]}"

  if [[ ! -f "$COLDSTART_BANK" || ! -f "$COLDSTART_SUMMARY" ]]; then
    log "cold start did not produce both skill_bank.yaml and summary.json"
    exit 1
  fi
fi

log "starting formal sequence: base -> skill -> grpo -> our"
exec env \
  CONFIG="$EVAL_CONFIG" \
  BACKEND=auto \
  LOG_GROUP="$LOG_GROUP" \
  STOP_ON_FAILURE=1 \
  bash "$ROOT_DIR/main.sh" \
  --gpus "$GPU_CSV" \
  --fresh \
  base skill grpo our
