#!/usr/bin/env bash
set -euo pipefail
trap '' HUP

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-}"
TASK_SET="${TASK_SET:-target50}"
SPLIT="${SPLIT:-target}"
TASK_YAML="${TASK_YAML:-$REPO_ROOT/configs/task_sets.yaml}"
N_EPISODES="${N_EPISODES:-50}"
N_ENVS="${N_ENVS:-5}"
N_ACTION_STEPS="${N_ACTION_STEPS:-8}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_ROOT/output/robocasa365_eval}"
LOG_ROOT="${LOG_ROOT:-$REPO_ROOT/output/logs}"
RUN_ID="${RUN_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
WMD_GPUS="${WMD_GPUS:-0 1 2}"
WMD_PORTS="${WMD_PORTS:-20101 20102 20103}"
STAGGER_SEC="${STAGGER_SEC:-75}"
SERVER_WARMUP_SEC="${SERVER_WARMUP_SEC:-300}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --task-set) TASK_SET="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --task-yaml) TASK_YAML="$2"; shift 2 ;;
    --n-episodes) N_EPISODES="$2"; shift 2 ;;
    --n-envs) N_ENVS="$2"; shift 2 ;;
    --n-action-steps) N_ACTION_STEPS="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --log-root) LOG_ROOT="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --gpus) WMD_GPUS="$2"; shift 2 ;;
    --ports) WMD_PORTS="$2"; shift 2 ;;
    --stagger-sec) STAGGER_SEC="$2"; shift 2 ;;
    --server-warmup-sec) SERVER_WARMUP_SEC="$2"; shift 2 ;;
    *)
      echo "[x] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$MODEL_PATH" ]]; then
  echo "[x] --model-path is required" >&2
  exit 1
fi
if [[ ! -e "$MODEL_PATH" ]]; then
  echo "[x] model path does not exist: $MODEL_PATH" >&2
  exit 1
fi
if [[ ! -f "$TASK_YAML" ]]; then
  echo "[x] task yaml not found: $TASK_YAML" >&2
  exit 1
fi

read -r -a GPUS <<< "$WMD_GPUS"
read -r -a PORTS <<< "$WMD_PORTS"
NUM_SHARDS="${#GPUS[@]}"
if [[ "$NUM_SHARDS" -eq 0 || "${#PORTS[@]}" -ne "$NUM_SHARDS" ]]; then
  echo "[x] gpus and ports must be non-empty and have the same length" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
MANIFEST="$LOG_ROOT/wmd_${TASK_SET}_${SPLIT}_${RUN_ID}.manifest"
{
  echo "run_id=$RUN_ID"
  echo "repo_root=$REPO_ROOT"
  echo "model_path=$MODEL_PATH"
  echo "task_yaml=$TASK_YAML"
  echo "task_set=$TASK_SET"
  echo "split=$SPLIT"
  echo "n_episodes=$N_EPISODES"
  echo "n_envs=$N_ENVS"
  echo "n_action_steps=$N_ACTION_STEPS"
  echo "num_shards=$NUM_SHARDS"
  echo "gpus=${GPUS[*]}"
  echo "ports=${PORTS[*]}"
} > "$MANIFEST"

echo "[i] launching $NUM_SHARDS shards"
for shard_index in "${!GPUS[@]}"; do
  gpu="${GPUS[$shard_index]}"
  port="${PORTS[$shard_index]}"
  shard_tag="shard${shard_index}of${NUM_SHARDS}"
  log_file="$LOG_ROOT/wmd_${TASK_SET}_${SPLIT}_${RUN_ID}_${shard_tag}_gpu${gpu}.log"
  pid_file="$LOG_ROOT/wmd_${TASK_SET}_${SPLIT}_${RUN_ID}_${shard_tag}_gpu${gpu}.pid"

  echo "[i] starting $shard_tag on gpu=$gpu port=$port"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    export SLURM_ARRAY_JOB_ID="$RUN_ID"
    SHARD_ARGS=(
      "$REPO_ROOT/scripts/eval_robocasa365.sh"
      --model-path "$MODEL_PATH"
      --task-yaml "$TASK_YAML"
      --task-set "$TASK_SET"
      --split "$SPLIT"
      --n-episodes "$N_EPISODES"
      --n-envs "$N_ENVS"
      --n-action-steps "$N_ACTION_STEPS"
      --server-port "$port"
      --server-warmup-sec "$SERVER_WARMUP_SEC"
      --output-root "$OUTPUT_ROOT"
      --num-shards "$NUM_SHARDS"
      --shard-index "$shard_index"
    )
    export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
    export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
    export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
    export PYTHONUNBUFFERED=1
    export TOKENIZERS_PARALLELISM=false
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

    exec bash "${SHARD_ARGS[@]}"
  ) > "$log_file" 2>&1 &

  pid="$!"
  disown "$pid" 2>/dev/null || true
  echo "$pid" > "$pid_file"
  {
    echo "${shard_tag}_gpu=$gpu"
    echo "${shard_tag}_port=$port"
    echo "${shard_tag}_pid=$pid"
    echo "${shard_tag}_log=$log_file"
  } >> "$MANIFEST"

  if [[ "$shard_index" -lt $((NUM_SHARDS - 1)) && "$STAGGER_SEC" -gt 0 ]]; then
    sleep "$STAGGER_SEC"
  fi
done

echo "[i] all shards launched"
echo "[i] manifest: $MANIFEST"
echo "[i] logs: $LOG_ROOT/wmd_${TASK_SET}_${SPLIT}_${RUN_ID}_shard*gpu*.log"
