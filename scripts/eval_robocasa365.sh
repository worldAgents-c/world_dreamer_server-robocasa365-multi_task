#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_PATH=""
TASK_SET="target50"
SPLIT="target"
N_EPISODES=50
N_ENVS=5
N_ACTION_STEPS=8
MAX_EPISODE_STEPS=720
EMBODIMENT_TAG="general_embodiment"
SERVER_HOST="127.0.0.1"
SERVER_BIND_HOST="127.0.0.1"
SERVER_PORT=5555
SERVER_DEVICE="cuda"
OUTPUT_ROOT="$REPO_ROOT/output/robocasa365_eval"
SERVER_WARMUP_SEC=300
TASK_YAML="$REPO_ROOT/configs/task_sets.yaml"
NUM_SHARDS=1
SHARD_INDEX=0
USE_TASK_HORIZON="${USE_TASK_HORIZON:-1}"
PY365="${PY365:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --task-set) TASK_SET="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --n-episodes) N_EPISODES="$2"; shift 2 ;;
    --n-envs) N_ENVS="$2"; shift 2 ;;
    --n-action-steps) N_ACTION_STEPS="$2"; shift 2 ;;
    --max-episode-steps) MAX_EPISODE_STEPS="$2"; shift 2 ;;
    --embodiment-tag) EMBODIMENT_TAG="$2"; shift 2 ;;
    --server-host) SERVER_HOST="$2"; shift 2 ;;
    --server-bind-host) SERVER_BIND_HOST="$2"; shift 2 ;;
    --server-port) SERVER_PORT="$2"; shift 2 ;;
    --server-device) SERVER_DEVICE="$2"; shift 2 ;;
    --python) PY365="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --server-warmup-sec) SERVER_WARMUP_SEC="$2"; shift 2 ;;
    --task-yaml) TASK_YAML="$2"; shift 2 ;;
    --num-shards) NUM_SHARDS="$2"; shift 2 ;;
    --shard-index) SHARD_INDEX="$2"; shift 2 ;;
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
if [[ ! -f "$TASK_YAML" ]]; then
  echo "[x] task yaml not found: $TASK_YAML" >&2
  exit 1
fi
if [[ "$SPLIT" != "pretrain" && "$SPLIT" != "target" ]]; then
  echo "[x] --split must be one of: pretrain, target" >&2
  exit 1
fi

load_tasks_from_yaml_section() {
  local yaml_file="$1"
  local section="$2"
  awk -v section="$section" '
    /^[A-Za-z0-9_]+:[[:space:]]*$/ {
      key=$1
      sub(":", "", key)
      in_section = (key == section)
      next
    }
    in_section && /^[[:space:]]*-[[:space:]]*/ {
      line=$0
      sub(/^[[:space:]]*-[[:space:]]*/, "", line)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
      if (length(line) > 0) print line
    }
  ' "$yaml_file"
}

load_task_horizons_from_yaml() {
  local yaml_file="$1"
  awk '
    /^task_horizons:[[:space:]]*$/ {
      in_section = 1
      next
    }
    in_section && /^[A-Za-z0-9_]+:[[:space:]]*$/ {
      exit
    }
    in_section && /^[[:space:]]+[A-Za-z0-9_]+:[[:space:]]*[0-9]+[[:space:]]*$/ {
      line = $0
      sub(/^[[:space:]]+/, "", line)
      split(line, kv, ":")
      key = kv[1]
      val = kv[2]
      gsub(/[[:space:]]/, "", val)
      print key "," val
    }
  ' "$yaml_file"
}

TASKS=()
if [[ "$TASK_SET" == "target50" ]]; then
  mapfile -t TASKS < <(
    {
      load_tasks_from_yaml_section "$TASK_YAML" "atomic_seen"
      load_tasks_from_yaml_section "$TASK_YAML" "composite_seen"
      load_tasks_from_yaml_section "$TASK_YAML" "composite_unseen"
    } | awk 'NF' | awk '!seen[$0]++'
  )
else
  mapfile -t TASKS < <(load_tasks_from_yaml_section "$TASK_YAML" "$TASK_SET")
fi

if [[ "${#TASKS[@]}" -eq 0 ]]; then
  echo "[x] no tasks loaded for task set: $TASK_SET" >&2
  exit 1
fi
if (( NUM_SHARDS < 1 || SHARD_INDEX >= NUM_SHARDS )); then
  echo "[x] invalid shard config: shard=$SHARD_INDEX num_shards=$NUM_SHARDS" >&2
  exit 1
fi

SELECTED_TASKS=()
for idx in "${!TASKS[@]}"; do
  if (( idx % NUM_SHARDS == SHARD_INDEX )); then
    SELECTED_TASKS+=("${TASKS[$idx]}")
  fi
done

declare -A TASK_HORIZONS=()
if [[ "$USE_TASK_HORIZON" != "0" ]]; then
  while IFS=, read -r task_name task_horizon; do
    if [[ -n "$task_name" && "$task_horizon" =~ ^[0-9]+$ ]]; then
      TASK_HORIZONS["$task_name"]="$task_horizon"
    fi
  done < <(load_task_horizons_from_yaml "$TASK_YAML")
fi

RUN_ID="${SLURM_ARRAY_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
EXP_NAME="$(basename "$MODEL_PATH")_${TASK_SET}_${SPLIT}_exp${RUN_ID}"
EXP_DIR="$OUTPUT_ROOT/$EXP_NAME"
SHARD_TAG="shard${SHARD_INDEX}of${NUM_SHARDS}"
SERVER_LOG_PATH="$EXP_DIR/server_${SHARD_TAG}.log"
SUMMARY_CSV="$EXP_DIR/summary_${SHARD_TAG}.csv"
mkdir -p "$EXP_DIR"

if [[ -n "${SERVER_PYTHON:-}" ]]; then
  SERVER_CMD=("$SERVER_PYTHON")
else
  SERVER_CMD=(uv run python)
fi

export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export WMD_ROBO_RAYROPE_GEOM_STRICT="${WMD_ROBO_RAYROPE_GEOM_STRICT:-1}"
export NO_ALBUMENTATIONS_UPDATE=1
export TOKENIZERS_PARALLELISM=false

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[i] stopping server pid=$SERVER_PID"
    kill "$SERVER_PID" || true
  fi
}
trap cleanup EXIT

echo "[i] repo: $REPO_ROOT"
echo "[i] model: $MODEL_PATH"
echo "[i] task_set=$TASK_SET split=$SPLIT shard=$SHARD_INDEX/$NUM_SHARDS selected=${#SELECTED_TASKS[@]}"

SERVER_ARGS=(
  -m wmd_eval_runtime.model_server
  --model-path "$MODEL_PATH"
  --embodiment-tag "$EMBODIMENT_TAG"
  --host "$SERVER_BIND_HOST"
  --port "$SERVER_PORT"
  --device "$SERVER_DEVICE"
)

"${SERVER_CMD[@]}" "${SERVER_ARGS[@]}" \
  > "$SERVER_LOG_PATH" 2>&1 &
SERVER_PID=$!

SERVER_HOST_TO_WAIT="$SERVER_HOST" \
SERVER_PORT_TO_WAIT="$SERVER_PORT" \
SERVER_PID_TO_WAIT="$SERVER_PID" \
SERVER_WAIT_TIMEOUT="$SERVER_WARMUP_SEC" \
python3 - <<'PY'
import os
import socket
import time

host = os.environ["SERVER_HOST_TO_WAIT"]
port = int(os.environ["SERVER_PORT_TO_WAIT"])
pid = int(os.environ["SERVER_PID_TO_WAIT"])
timeout = float(os.environ["SERVER_WAIT_TIMEOUT"])
deadline = time.time() + timeout
last_error = None
while time.time() < deadline:
    if os.system(f"kill -0 {pid} >/dev/null 2>&1") != 0:
        raise SystemExit(f"server process {pid} exited before port {host}:{port} became ready")
    try:
        with socket.create_connection((host, port), timeout=2):
            print(f"[i] server port ready: {host}:{port}")
            break
    except OSError as exc:
        last_error = exc
        time.sleep(2)
else:
    raise SystemExit(f"timed out waiting for server port {host}:{port}: {last_error}")
PY

echo "task,success_rate,log_file" > "$SUMMARY_CSV"

for task in "${SELECTED_TASKS[@]}"; do
  env_name="robocasa/${task}"
  task_dir="$EXP_DIR/$task"
  log_file="$task_dir/eval.log"
  mkdir -p "$task_dir"
  task_max_episode_steps="$MAX_EPISODE_STEPS"
  if [[ -n "${TASK_HORIZONS[$task]:-}" ]]; then
    task_max_episode_steps="${TASK_HORIZONS[$task]}"
  fi

  echo "[i] evaluating $env_name horizon=$task_max_episode_steps"
  PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" \
  "$PY365" -m wmd_eval_runtime.robocasa365.rollout \
    --n-episodes "$N_EPISODES" \
    --policy-client-host "$SERVER_HOST" \
    --policy-client-port "$SERVER_PORT" \
    --max-episode-steps "$task_max_episode_steps" \
    --env-name "$env_name" \
    --n-action-steps "$N_ACTION_STEPS" \
    --n-envs "$N_ENVS" \
    --robocasa-split "$SPLIT" \
    --video-dir "$task_dir/videos" \
    > "$log_file" 2>&1

  rate="$("$PY365" - <<PY
import re
rate = "NA"
with open(r"$log_file", "r", encoding="utf-8") as f:
    for line in f:
        m = re.search(r"success rate:\s*([0-9.]+)", line)
        if m:
            rate = m.group(1)
print(rate)
PY
)"
  echo "${task},${rate},${log_file}" >> "$SUMMARY_CSV"
done

echo "[i] finished shard summary: $SUMMARY_CSV"
