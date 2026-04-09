#!/bin/bash
# eval_rl_ckpt.sh - Evaluate RL-trained checkpoint on LIBERO Spatial (WAN world model)
# Usage: bash eval_rl_ckpt.sh
#   CKPT_PATH=...      - path to RL .pt checkpoint to evaluate (required)
#   EVAL_NUM_ENVS=496  - number of parallel eval environments (default: 496)
#   NUM_NODES=1        - number of nodes (default: 1)
#
# Example:
#   CKPT_PATH=/path/to/logs/run/checkpoints/global_step_100/actor.pt \
#   bash eval_rl_ckpt.sh

set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRETRAINED_DIR="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/pretrained_models"

# Model paths
VLA_MODEL_PATH="$PRETRAINED_DIR/Openvla-oft-SFT-libero-spatial-traj1"
WAN_MODEL_PATH="$PRETRAINED_DIR/RLinf-Wan-Libero-Spatial"

# Activate venv
VENV_DIR="/opt/tiger/RLinf/.venv"
source "$VENV_DIR/bin/activate"

# Require CKPT_PATH
if [ -z "${CKPT_PATH}" ]; then
    echo "ERROR: CKPT_PATH is not set." >&2
    echo "Usage: CKPT_PATH=/path/to/checkpoints/global_step_N/actor.pt bash eval_rl_ckpt.sh" >&2
    exit 1
fi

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
WANDB_RUN_NAME="f1-85-eval-2"
mkdir -p /tmp/wandb

# Config - use dedicated eval config with Libero-Spatial
CONFIG_NAME="wan_libero_spatial_grpo_openvlaoft"

# Derive a short run label from checkpoint path (e.g. global_step_100)
CKPT_LABEL="$(basename "$(dirname "${CKPT_PATH}")")-$(basename "${CKPT_PATH}" .pt)"
LOG_DIR="${REPO_DIR}/logs/f1-85-eval-2"
LOCAL_LOG_DIR="/tmp/rlinf_logs/$(basename "${LOG_DIR}")"
mkdir -p "${LOG_DIR}" "${LOCAL_LOG_DIR}"

echo "============================================"
echo "  Eval RL Checkpoint (Libero-Spatial)"
echo "============================================"
echo "VLA Model:   $VLA_MODEL_PATH"
echo "RL Ckpt:     $CKPT_PATH"
echo "Eval Envs:   ${EVAL_NUM_ENVS:-496}"
echo "Config:      $CONFIG_NAME"
echo "Log Dir:     $LOG_DIR"
echo "Local Log:   $LOCAL_LOG_DIR"
echo "Python:      $(which python)"
echo ""

# Verify model directories exist
if [ ! -d "$VLA_MODEL_PATH" ]; then
    echo "ERROR: VLA model not found at $VLA_MODEL_PATH" >&2
    exit 1
fi
if [ ! -d "$WAN_MODEL_PATH" ]; then
    echo "ERROR: WAN model not found at $WAN_MODEL_PATH" >&2
    exit 1
fi
if [ ! -f "$CKPT_PATH" ]; then
    echo "ERROR: RL checkpoint not found at $CKPT_PATH" >&2
    exit 1
fi

CMD="python ${EMBODIED_PATH}/eval_embodied_agent.py \
    --config-path ${EMBODIED_PATH}/config/ \
    --config-name ${CONFIG_NAME} \
    runner.logger.log_path=${LOG_DIR} \
    'runner.logger.logger_backends=[wandb]' \
    runner.logger.experiment_name=eval-rl-${CKPT_LABEL} \
    runner.ckpt_path=${CKPT_PATH} \
    runner.logger.experiment_name=${WANDB_RUN_NAME:-wan_spatial_$(date +%m%d_%H%M%S)} \
    actor.model.model_path=${VLA_MODEL_PATH} \
    rollout.model.model_path=${VLA_MODEL_PATH} \
    env.train.wan_wm_hf_ckpt_path=${WAN_MODEL_PATH} \
    cluster.num_nodes=${NUM_NODES:-1} \
    env.eval.total_num_envs=${EVAL_NUM_ENVS:-496}"

echo "Command: $CMD"
echo "$CMD" > "${LOG_DIR}/eval_cmd.log"
echo ""

LOCAL_EVAL_LOG="${LOCAL_LOG_DIR}/eval.log"

# 后台每 10 秒同步本地 log 到 HDFS
(while sleep 10; do cp "${LOCAL_EVAL_LOG}" "${LOG_DIR}/eval.log" 2>/dev/null; done) &
SYNC_PID=$!
trap "kill ${SYNC_PID} 2>/dev/null; cp '${LOCAL_EVAL_LOG}' '${LOG_DIR}/eval.log' 2>/dev/null" EXIT

eval ${CMD} 2>&1 | stdbuf -oL tee -a "${LOCAL_EVAL_LOG}"
