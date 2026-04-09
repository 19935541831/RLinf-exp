#!/bin/bash
# train_wan_spatial.sh - Launch OpenVLA-OFT + WAN Libero-Spatial GRPO training
# Usage: bash train_wan_spatial.sh

set -eo pipefail

REPO_DIR="/mnt/hdfs/zhufangqi/devbox/RLinf"
PRETRAINED_DIR="/mnt/hdfs/zhufangqi/devbox/pretrained_models"

# Model paths
VLA_MODEL_PATH="$PRETRAINED_DIR/Openvla-oft-SFT-libero-spatial-traj1"
WAN_MODEL_PATH="$PRETRAINED_DIR/RLinf-Wan-Libero-Spatial"
WAN_MODEL_DIT_PATH="/mnt/hdfs/zhufangqi/devbox/pretrained_models/Wan2.2-TI2V-5B-sft/epoch-2599.safetensors"
# RUSUME_DIR="/mnt/hdfs/zhufangqi/devbox/RLinf/logs/f1-85-train-resume/f1-85-train-resume/checkpoints/global_step_380"
VENV_DIR="/opt/tiger/rlinf_env"
WANDB_RUN_NAME="f1-85-train-infinity_$(date +'%m%d_%H%M%S')"
# Activate venv
VENV_DIR="${VENV_DIR:-/tmp/rlinf_venv}"
source "$VENV_DIR/bin/activate"

EVAL_BEFORE_TRAIN=True
MAX_EPOCHS="${MAX_EPOCHS:-1000000}"
# Keep WAN generation responsive during the first rollout.
WAN_INFERENCE_BATCH_SIZE="${WAN_INFERENCE_BATCH_SIZE:-1}"

# Environment setup
export EMBODIED_PATH="$REPO_DIR/examples/embodiment"
export REPO_PATH="$REPO_DIR"
export PYTHONPATH="${REPO_DIR}:$PYTHONPATH"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export ROBOT_PLATFORM="LIBERO"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONUNBUFFERED=1
export RLINF_COLLECTIVE_PORT_POOL_START=52000
export RLINF_COLLECTIVE_PORT_POOL_END=62000

# Distributed training network config
if [ "${NUM_NODES:-1}" -gt 1 ]; then
    # Multi-node: use head node IP, don't restrict interfaces
    export MASTER_ADDR="${HEAD_IP:-127.0.0.1}"
    export MASTER_PORT=29500
    unset GLOO_SOCKET_IFNAME
else
    # Single-node: use localhost, restrict GLOO to avoid IPv6 issues
    export MASTER_ADDR=127.0.0.1
    export MASTER_PORT=29500
    export GLOO_SOCKET_IFNAME=lo
fi
# For multi-node: set RAY_ADDRESS to connect to existing cluster
# For single-node: unset RAY_ADDRESS to auto-start
if [ "${NUM_NODES:-1}" -gt 1 ]; then
    # Wrap IPv6 in brackets for proper URL parsing
    _HEAD="${HEAD_IP:-127.0.0.1}"
    if echo "$_HEAD" | grep -q ":"; then
        export RAY_ADDRESS="[${_HEAD}]:6379"
    else
        export RAY_ADDRESS="${_HEAD}:6379"
    fi
fi
unset NCCL_SOCKET_IFNAME

# Proxy for any network access during training
# export http_proxy=http://sys-proxy-rd-relay.byted.org:8118
# export https_proxy=http://sys-proxy-rd-relay.byted.org:8118
# export no_proxy=.byted.org
export HF_ENDPOINT=https://hf-mirror.com

# WandB logging
export WANDB_API_KEY="1ffba3f6afe0d59ce6267833cd36a695f3719b25"
export WANDB_DIR="/tmp/wandb"
export WANDB_SYNC_INTERVAL_SECONDS=10
export WANDB__REQUIRE_CORE=false
export WANDB_START_METHOD=thread
mkdir -p /tmp/wandb

# Config
CONFIG_NAME="wan_libero_spatial_grpo_openvlaoft"
# LOG_DIR="${REPO_DIR}/logs/$(date +'%Y%m%d-%H%M%S')-${CONFIG_NAME}"
LOG_DIR="${REPO_DIR}/logs/f1-85-train-infinity-$(date +'%m%d_%H%M%S')"

LOCAL_LOG_DIR="/tmp/rlinf_logs/$(basename "${LOG_DIR}")"
mkdir -p "${LOG_DIR}" "${LOCAL_LOG_DIR}"

echo "============================================"
echo "  WAN Libero-Spatial GRPO Training"
echo "============================================"
echo "VLA Model:   $VLA_MODEL_PATH"
echo "WAN Model:   $WAN_MODEL_PATH"
echo "Config:      $CONFIG_NAME"
echo "Max Epochs:  $MAX_EPOCHS"
echo "WAN Micro-BS:${WAN_INFERENCE_BATCH_SIZE}"
echo "Log Dir:     $LOG_DIR"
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

# rollout_epoch

# Launch training with model path overrides
CMD="python ${EMBODIED_PATH}/train_embodied_agent.py \
    --config-path ${EMBODIED_PATH}/config/ \
    --config-name ${CONFIG_NAME} \
    runner.logger.log_path=${LOG_DIR} \
    'runner.logger.logger_backends=[wandb]' \
    actor.model.model_path=${VLA_MODEL_PATH} \
    actor.enable_offload=True \
    actor.global_batch_size=65536 \
    rollout.model.model_path=${VLA_MODEL_PATH} \
    rollout.enable_offload=True \
    env.train.wan_wm_hf_ckpt_path=${WAN_MODEL_PATH} \
    env.train.model_path=${WAN_MODEL_DIT_PATH} \
    runner.eval_before_train=${EVAL_BEFORE_TRAIN:-False} \
    runner.max_epochs=${MAX_EPOCHS} \
    runner.val_check_interval=10 \
    runner.save_interval=10 \
    runner.resume_dir=${RUSUME_DIR:-null} \
    runner.per_worker_log=True \
    runner.logger.experiment_name=${WANDB_RUN_NAME:-wan_spatial_$(date +%m%d_%H%M%S)} \
    algorithm.eval_rollout_epoch=1 \
    algorithm.sampling_params.temperature_eval=-1 \
    actor.model.attn_implementation=eager \
    +rollout.model.attn_implementation=eager \
    algorithm.rollout_epoch=16 \
    cluster.num_nodes=${NUM_NODES:-1} \
    env.train.total_num_envs=${TRAIN_NUM_ENVS:-64} \
    env.eval.total_num_envs=${EVAL_NUM_ENVS:-512} \
    +env.eval.target_num_states=${EVAL_TARGET_NUM_STATES:-500} \
    env.eval.seed=${EVAL_SEED:-0} \
    env.eval.use_fixed_reset_state_ids=True \
    env.eval.use_ordered_reset_state_ids=True \
    env.eval.auto_reset=False \
    env.eval.specific_reset_id=null"

echo "Command: $CMD"
echo "$CMD" > "${LOG_DIR}/train_cmd.log"
echo ""

LOCAL_TRAIN_LOG="${LOCAL_LOG_DIR}/train.log"

# 后台每 10 秒同步本地 log 到 HDFS
(while sleep 10; do cp "${LOCAL_TRAIN_LOG}" "${LOG_DIR}/train.log" 2>/dev/null; done) &
SYNC_PID=$!
trap "kill ${SYNC_PID} 2>/dev/null; cp '${LOCAL_TRAIN_LOG}' '${LOG_DIR}/train.log'" EXIT

eval ${CMD} 2>&1 | stdbuf -oL grep -v "robosuite WARNING" | stdbuf -oL tee -a "${LOCAL_TRAIN_LOG}"