#!/bin/bash
# eval_wan_spatial.sh - Evaluate policy success rate using WAN world model (no real env)
# Usage: bash eval_wan_spatial.sh
#   EVAL_NUM_ENVS=500  - number of parallel eval environments (default: 500)
#   CKPT_PATH=...      - path to .pt checkpoint to evaluate (optional)
#   NUM_NODES=1        - number of nodes (default: 1)

set -eo pipefail

REPO_DIR="/mnt/hdfs/zhufangqi/devbox/RLinf"
PRETRAINED_DIR="/mnt/hdfs/zhufangqi/devbox/pretrained_models"

# Model paths
VLA_MODEL_PATH="$PRETRAINED_DIR/Openvla-oft-SFT-libero-spatial-traj1"
WAN_MODEL_PATH="$PRETRAINED_DIR/RLinf-Wan-Libero-Spatial"
WAN_CKPT_PATH="$PRETRAINED_DIR/Wan2.2-TI2V-5B-sft/epoch-2599.safetensors"

# Activate venv
VENV_DIR="/opt/tiger/rlinf_env"
source "$VENV_DIR/bin/activate"

# Environment setup
export EMBODIED_PATH="$REPO_DIR/examples/embodiment"
export REPO_PATH="$REPO_DIR"
export PYTHONPATH="${REPO_DIR}:$PYTHONPATH"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export ROBOT_PLATFORM="LIBERO"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONUNBUFFERED=1

# Distributed training network config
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
fi
unset NCCL_SOCKET_IFNAME

export HF_ENDPOINT=https://hf-mirror.com

# WandB logging
export WANDB_API_KEY="1ffba3f6afe0d59ce6267833cd36a695f3719b25"
export WANDB_DIR="/tmp/wandb"
export WANDB_SYNC_INTERVAL_SECONDS=10
export WANDB__REQUIRE_CORE=false
export WANDB_START_METHOD=thread
mkdir -p /tmp/wandb

# Config - use dedicated eval config with WAN world model in defaults
CONFIG_NAME="wan_libero_spatial_eval_wm"
LOG_DIR="${REPO_DIR}/logs/$(date +'%Y%m%d-%H%M%S')-eval-wm"
LOCAL_LOG_DIR="/tmp/rlinf_logs/$(basename "${LOG_DIR}")"
mkdir -p "${LOG_DIR}" "${LOCAL_LOG_DIR}"

echo "============================================"
echo "  WAN World Model Evaluation (eval-only)"
echo "============================================"
echo "VLA Model:   $VLA_MODEL_PATH"
echo "WAN Assets:  $WAN_MODEL_PATH"
echo "WAN Ckpt:    $WAN_CKPT_PATH"
echo "Eval Envs:   ${EVAL_NUM_ENVS:-512}"
echo "Checkpoint:  ${CKPT_PATH:-none (use base model)}"
echo "Config:      $CONFIG_NAME"
echo "Log Dir:     $LOG_DIR"
echo "Local Log:   $LOCAL_LOG_DIR"
echo "Python:      $(which python)"
echo ""

# Verify models exist
if [ ! -d "$VLA_MODEL_PATH" ]; then
    echo "ERROR: VLA model not found at $VLA_MODEL_PATH" >&2
    exit 1
fi
if [ ! -d "$WAN_MODEL_PATH" ]; then
    echo "ERROR: WAN model not found at $WAN_MODEL_PATH" >&2
    exit 1
fi
if [ ! -f "$WAN_CKPT_PATH" ]; then
    echo "ERROR: WAN checkpoint not found at $WAN_CKPT_PATH" >&2
    exit 1
fi

# Build ckpt_path override
CKPT_OVERRIDE=""
if [ -n "${CKPT_PATH}" ]; then
    CKPT_OVERRIDE="runner.ckpt_path=${CKPT_PATH}"
fi

# Launch eval-only with world model environments
CMD="python ${EMBODIED_PATH}/eval_embodied_agent.py \
    --config-path ${EMBODIED_PATH}/config/ \
    --config-name ${CONFIG_NAME} \
    runner.logger.log_path=${LOG_DIR} \
    'runner.logger.logger_backends=[wandb]' \
    actor.model.model_path=${VLA_MODEL_PATH} \
    actor.model.implement_version=official \
    +actor.model.proprio_dim=8 \
    rollout.model.model_path=${VLA_MODEL_PATH} \
    env.train.wan_wm_hf_ckpt_path=${WAN_MODEL_PATH} \
    env.train.model_path=${WAN_CKPT_PATH} \
    env.eval.model_path=${WAN_CKPT_PATH} \
    cluster.num_nodes=${NUM_NODES:-1} \
    env.eval.total_num_envs=${EVAL_NUM_ENVS:-512} \
    +env.eval.target_num_states=${EVAL_TARGET_NUM_STATES:-500} \
    env.eval.seed=${EVAL_SEED:-0} \
    env.eval.use_fixed_reset_state_ids=True \
    env.eval.use_ordered_reset_state_ids=True \
    env.eval.auto_reset=False \
    env.eval.specific_reset_id=null \
    actor.model.center_crop=${CENTER_CROP:-True} \
    ${CKPT_OVERRIDE}"

echo "Command: $CMD"
echo "$CMD" > "${LOG_DIR}/eval_cmd.log"
echo ""

LOCAL_EVAL_LOG="${LOCAL_LOG_DIR}/eval.log"

# 后台每 10 秒同步本地 log 到 HDFS
(while sleep 10; do cp "${LOCAL_EVAL_LOG}" "${LOG_DIR}/eval.log" 2>/dev/null; done) &
SYNC_PID=$!
trap "kill ${SYNC_PID} 2>/dev/null; cp '${LOCAL_EVAL_LOG}' '${LOG_DIR}/eval.log' 2>/dev/null" EXIT

eval ${CMD} 2>&1 | stdbuf -oL tee -a "${LOCAL_EVAL_LOG}"
