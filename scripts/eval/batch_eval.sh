#!/bin/bash
# batch_eval.sh - Batch evaluate checkpoints on WM or Sim
# Usage: bash batch_eval.sh <wm|sim> <step1> <step2> ...
# Example: bash batch_eval.sh wm 260 240 220 200
#          bash batch_eval.sh sim 0       # 0 = SFT baseline (no ckpt)
set -eo pipefail

EVAL_TYPE="${1:?Usage: bash batch_eval.sh <wm|sim> <step1> <step2> ...}"
shift
STEPS=("$@")

if [ ${#STEPS[@]} -eq 0 ]; then
    echo "ERROR: No steps specified" >&2
    exit 1
fi

REPO_DIR="/mnt/hdfs/zhufangqi/devbox/RLinf"
PRETRAINED_DIR="/mnt/hdfs/zhufangqi/devbox/pretrained_models"
VLA_PATH="$PRETRAINED_DIR/Openvla-oft-SFT-libero-spatial-traj1"
WAN_PATH="$PRETRAINED_DIR/RLinf-Wan-Libero-Spatial"
WAN_CKPT_PATH="$PRETRAINED_DIR/Wan2.2-TI2V-5B-sft/epoch-2599.safetensors"

CKPT_DIR="${CKPT_DIR:-/mnt/hdfs/zhufangqi/devbox/RLinf/logs/f1-85-train-resume/f1-85-train-resume/checkpoints}"

LOCK_FILE="/tmp/eval_results_$(date +'%Y%m%d-%H%M%S').lock"
BATCH_TIMESTAMP="$(date +'%Y%m%d-%H%M%S')"
BATCH_RUN_ID="${BATCH_RUN_ID:-batch-eval-${EVAL_TYPE}-${BATCH_TIMESTAMP}}"
BATCH_EXPERIMENT_NAME="${BATCH_EXPERIMENT_NAME:-${BATCH_RUN_ID}}"
WANDB_PROJECT_NAME="${WANDB_PROJECT_NAME:-rlinf_eval}"
BATCH_LOG_ROOT="$REPO_DIR/logs/batch-eval-${EVAL_TYPE}/${BATCH_RUN_ID}"
LOCAL_BATCH_LOG_ROOT="/tmp/rlinf_logs/${BATCH_RUN_ID}"
CSV_FILE="$BATCH_LOG_ROOT/eval_results.csv"
VENV_DIR="${VENV_DIR:-/opt/tiger/rlinf_env}"
source "$VENV_DIR/bin/activate"

# Setup LIBERO if sim eval
if [ "$EVAL_TYPE" = "sim" ]; then
    SP="/tmp/rlinf_venv/lib/python3.11/site-packages/libero/libero"
    ED="/tmp/rlinf_venv/libero/libero/libero"
    mkdir -p "$SP"
    for D in init_files bddl_files assets; do
        [ -d "$SP/$D" ] || cp -r "$ED/$D" "$SP/$D" 2>/dev/null && true
    done
    LIBERO_PKG=$(pip show libero 2>/dev/null | grep Location | awk '{print $2}')
    mkdir -p ~/.libero
    cat > ~/.libero/config.yaml << LIBEOF
benchmark_root: ${LIBERO_PKG}/libero/libero
bddl_files: ${LIBERO_PKG}/libero/libero/bddl_files
init_states: ${LIBERO_PKG}/libero/libero/init_files
datasets: ${LIBERO_PKG}/libero/libero/datasets
assets: ${LIBERO_PKG}/libero/libero/assets
LIBEOF
fi

# Common env vars
export EMBODIED_PATH="$REPO_DIR/examples/embodiment"
export REPO_PATH="$REPO_DIR"
export PYTHONPATH="${REPO_DIR}:$PYTHONPATH"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export ROBOT_PLATFORM="LIBERO"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONUNBUFFERED=1

if [ "${NUM_NODES:-1}" -gt 1 ]; then
    export MASTER_ADDR="${HEAD_IP:-127.0.0.1}"
    export MASTER_PORT=29500
    unset GLOO_SOCKET_IFNAME
else
    export MASTER_ADDR=127.0.0.1
    export MASTER_PORT=29500
    export GLOO_SOCKET_IFNAME=lo
fi
if [ "${NUM_NODES:-1}" -gt 1 ]; then
    _HEAD="${HEAD_IP:-127.0.0.1}"
    if echo "$_HEAD" | grep -q ":"; then
        export RAY_ADDRESS="[${_HEAD}]:6379"
    else
        export RAY_ADDRESS="${_HEAD}:6379"
    fi
else
    unset RAY_ADDRESS
fi
unset NCCL_SOCKET_IFNAME
export HF_ENDPOINT=https://hf-mirror.com
export WANDB_API_KEY="1ffba3f6afe0d59ce6267833cd36a695f3719b25"
export WANDB_DIR="/tmp/wandb/${BATCH_RUN_ID}"
export WANDB_SYNC_INTERVAL_SECONDS=10
export WANDB__REQUIRE_CORE=false
export WANDB_START_METHOD=thread
mkdir -p "$WANDB_DIR" "$BATCH_LOG_ROOT" "$LOCAL_BATCH_LOG_ROOT"

# Select config
if [ "$EVAL_TYPE" = "wm" ]; then
    CONFIG_NAME="wan_libero_spatial_eval_wm"
elif [ "$EVAL_TYPE" = "sim" ]; then
    CONFIG_NAME="wan_libero_spatial_eval_sim"
else
    echo "ERROR: EVAL_TYPE must be 'wm' or 'sim', got '$EVAL_TYPE'" >&2
    exit 1
fi

# Create CSV header if not exists
if [ ! -f "$CSV_FILE" ]; then
    echo "step,eval_type,success_once,return,episode_len,reward,num_trajectories,time_seconds" > "$CSV_FILE"
fi

# Resolve ckpt path directly from global_step under a single checkpoint dir
resolve_ckpt_path() {
    local step=$1
    if [ "$step" -eq 0 ]; then
        echo ""  # SFT baseline, no ckpt
        return
    fi
    echo "${CKPT_DIR}/global_step_${step}/actor/model_state_dict/full_weights.pt"
}

# Append result to CSV with file locking
append_csv() {
    local line="$1"
    (
        flock -w 10 200
        echo "$line" >> "$CSV_FILE"
    ) 200>"$LOCK_FILE"
}

echo "============================================"
echo "  Batch Eval: ${EVAL_TYPE} | ${#STEPS[@]} checkpoints"
echo "  Steps: ${STEPS[*]}"
echo "  Config: $CONFIG_NAME"
echo "  Ckpt Dir: $CKPT_DIR"
echo "  WandB Run: $BATCH_EXPERIMENT_NAME ($BATCH_RUN_ID)"
echo "  Batch Log Root: $BATCH_LOG_ROOT"
echo "============================================"
echo ""

if [ ! -d "$VLA_PATH" ]; then
    echo "ERROR: VLA model not found at $VLA_PATH" >&2
    exit 1
fi
if [ ! -d "$WAN_PATH" ]; then
    echo "ERROR: WAN model not found at $WAN_PATH" >&2
    exit 1
fi
if [ "$EVAL_TYPE" = "wm" ] && [ ! -f "$WAN_CKPT_PATH" ]; then
    echo "ERROR: WAN checkpoint not found at $WAN_CKPT_PATH" >&2
    exit 1
fi

for STEP in "${STEPS[@]}"; do
    CKPT_PATH=$(resolve_ckpt_path "$STEP")

    if [ -n "$CKPT_PATH" ]; then
        if [ ! -f "$CKPT_PATH" ]; then
            echo "WARNING: ckpt not found at $CKPT_PATH, skipping step $STEP"
            continue
        fi
        echo ">>> Step $STEP | ckpt: $CKPT_PATH"
    else
        echo ">>> Step 0 (SFT baseline) | no ckpt"
    fi


    LOG_DIR="$BATCH_LOG_ROOT/step_${STEP}"
    LOCAL_LOG="$LOCAL_BATCH_LOG_ROOT/step_${STEP}.log"
    mkdir -p "$LOG_DIR"

    CMD=(
        python "${EMBODIED_PATH}/eval_embodied_agent.py"
        --config-path "${EMBODIED_PATH}/config/"
        --config-name "${CONFIG_NAME}"
        "runner.logger.log_path=${LOG_DIR}"
        "runner.logger.project_name=${WANDB_PROJECT_NAME}"
        "runner.logger.experiment_name=${BATCH_EXPERIMENT_NAME}"
        "runner.logger.logger_backends=[wandb]"
        "+runner.logger.wandb_run_id=${BATCH_RUN_ID}"
        "+runner.logger.wandb_resume=allow"
        "+runner.logger.wandb_job_type=batch_eval"
        "+runner.logger.wandb_group=batch_eval_${EVAL_TYPE}"
        "+runner.eval_log_step=${STEP}"
        "actor.model.model_path=${VLA_PATH}"
        "actor.model.implement_version=official"
        "+actor.model.proprio_dim=8"
        "rollout.model.model_path=${VLA_PATH}"
        "env.train.wan_wm_hf_ckpt_path=${WAN_PATH}"
        "cluster.num_nodes=${NUM_NODES:-1}"
        "env.eval.total_num_envs=${EVAL_NUM_ENVS:-512}"
        "+env.eval.target_num_states=${EVAL_TARGET_NUM_STATES:-500}"
        "env.eval.seed=${EVAL_SEED:-0}"
        "env.eval.use_fixed_reset_state_ids=True"
        "env.eval.use_ordered_reset_state_ids=True"
        "env.eval.auto_reset=False"
        "env.eval.specific_reset_id=null"
        "actor.model.center_crop=${CENTER_CROP:-True}"
    )

    if [ "$EVAL_TYPE" = "wm" ]; then
        CMD+=(
            "env.train.model_path=${WAN_CKPT_PATH}"
            "env.eval.model_path=${WAN_CKPT_PATH}"
        )
    fi

    if [ -n "$CKPT_PATH" ]; then
        CMD+=("runner.ckpt_path=${CKPT_PATH}")
    fi

    START_TIME=$(date +%s)

    # Background log sync
    (while sleep 10; do cp "$LOCAL_LOG" "$LOG_DIR/eval.log" 2>/dev/null; done) &
    SYNC_PID=$!

    printf '%q ' "${CMD[@]}" > "$LOG_DIR/eval_cmd.log"
    echo >> "$LOG_DIR/eval_cmd.log"

    # Run eval and capture metrics
    set +e
    "${CMD[@]}" 2>&1 | stdbuf -oL tee -a "$LOCAL_LOG"
    EXIT_CODE=$?
    set -e

    kill $SYNC_PID 2>/dev/null || true
    cp "$LOCAL_LOG" "$LOG_DIR/eval.log" 2>/dev/null || true

    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    if [ $EXIT_CODE -eq 0 ]; then
        # Extract metrics from log
        METRICS=$(grep -o "eval/success_once.*eval/num_trajectories.*}" "$LOCAL_LOG" | tail -1)
        SUCCESS=$(echo "$METRICS" | grep -oP "success_once': array\(\K[0-9.]+")
        RETURN=$(echo "$METRICS" | grep -oP "'eval/return': array\(\K[0-9.]+")
        EP_LEN=$(echo "$METRICS" | grep -oP "episode_len': array\(\K[0-9.]+")
        REWARD=$(echo "$METRICS" | grep -oP "'eval/reward': array\(\K[0-9e.+-]+")
        NUM_TRAJ=$(echo "$METRICS" | grep -oP "num_trajectories': \K[0-9]+")

        append_csv "$STEP,$EVAL_TYPE,$SUCCESS,$RETURN,$EP_LEN,$REWARD,$NUM_TRAJ,$ELAPSED"

        echo ""
        echo ">>> Step $STEP ${EVAL_TYPE} DONE: success=${SUCCESS}, return=${RETURN}, time=${ELAPSED}s ($((ELAPSED/60))m$((ELAPSED%60))s)"
        echo ""
    else
        append_csv "$STEP,$EVAL_TYPE,FAILED,,,,,${ELAPSED}"
        echo ""
        echo ">>> Step $STEP ${EVAL_TYPE} FAILED (exit=$EXIT_CODE) after ${ELAPSED}s"
        echo ""
    fi
done

echo "============================================"
echo "  Batch eval complete! Results: $CSV_FILE"
echo "============================================"
