#!/bin/bash
# run_one_eval.sh - Run a single eval (one ckpt, one type)
# Usage: bash run_one_eval.sh <wm|sim> <step>
#   step=0 means SFT baseline (no ckpt)
#   step>0 loads ckpt from unified checkpoint dir
set -uo pipefail

EVAL_TYPE="${1:?Usage: bash run_one_eval.sh <wm|sim> <step>}"
STEP="${2:?Usage: bash run_one_eval.sh <wm|sim> <step>}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source /tmp/rlinf_venv/bin/activate

PRETRAINED_DIR="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/pretrained_models"
VLA_PATH="$PRETRAINED_DIR/Openvla-oft-SFT-libero-spatial-traj1"
WAN_PATH="$PRETRAINED_DIR/RLinf-Wan-Libero-Spatial"
CKPT_DIR="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/RLinf/logs/f1-85-train-resume/f1-85-train-resume/checkpoints"
CSV_FILE="$REPO_DIR/logs/eval_results.csv"

export EMBODIED_PATH="$REPO_DIR/examples/embodiment"
export REPO_PATH="$REPO_DIR"
export PYTHONPATH="${REPO_DIR}:$PYTHONPATH"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export ROBOT_PLATFORM="LIBERO"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONUNBUFFERED=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export GLOO_SOCKET_IFNAME=lo
unset NCCL_SOCKET_IFNAME
unset RAY_ADDRESS
export HF_ENDPOINT=https://hf-mirror.com
export WANDB_API_KEY="1ffba3f6afe0d59ce6267833cd36a695f3719b25"
export WANDB_DIR="/tmp/wandb"
export WANDB_SYNC_INTERVAL_SECONDS=10
export WANDB__REQUIRE_CORE=false
export WANDB_START_METHOD=thread
mkdir -p /tmp/wandb

# Clean up
ray stop --force 2>/dev/null || true
rm -f /home/tiger/.libero/.config_lock 2>/dev/null || true
sleep 2

# Config
if [ "$EVAL_TYPE" = "wm" ]; then
    CONFIG_NAME="wan_libero_spatial_eval_wm"
elif [ "$EVAL_TYPE" = "sim" ]; then
    CONFIG_NAME="wan_libero_spatial_eval_sim"
else
    echo "ERROR: type must be 'wm' or 'sim'" >&2
    exit 1
fi

# Resolve ckpt
CKPT_OVERRIDE=""
if [ "$STEP" -gt 0 ]; then
    CKPT_PATH="$CKPT_DIR/global_step_${STEP}/actor/model_state_dict/full_weights.pt"
    if [ ! -f "$CKPT_PATH" ]; then
        echo "SKIP: ckpt not found $CKPT_PATH"
        exit 1
    fi
    CKPT_OVERRIDE="runner.ckpt_path=${CKPT_PATH}"
    echo ">>> Step $STEP | type=$EVAL_TYPE | ckpt: $CKPT_PATH"
else
    echo ">>> Step 0 (SFT baseline) | type=$EVAL_TYPE"
fi

LOG_DIR="$REPO_DIR/logs/batch-eval-${EVAL_TYPE}/step_${STEP}"
mkdir -p "$LOG_DIR"

START=$(date +%s)

python ${EMBODIED_PATH}/eval_embodied_agent.py \
    --config-path ${EMBODIED_PATH}/config/ \
    --config-name ${CONFIG_NAME} \
    runner.logger.log_path=${LOG_DIR} \
    "runner.logger.logger_backends=[wandb]" \
    runner.logger.experiment_name=batch_eval_${EVAL_TYPE}_step${STEP} \
    actor.model.model_path=${VLA_PATH} \
    rollout.model.model_path=${VLA_PATH} \
    env.train.wan_wm_hf_ckpt_path=${WAN_PATH} \
    cluster.num_nodes=1 \
    env.eval.total_num_envs=496 \
    ${CKPT_OVERRIDE} 2>&1 | tee "$LOG_DIR/eval.log"

END=$(date +%s)
ELAPSED=$((END - START))

# Extract and append to CSV - try Python dict format first, then wandb format
METRICS_DICT=$(grep "eval/success_once.*array" "$LOG_DIR/eval.log" 2>/dev/null | tail -1)
if [ -n "$METRICS_DICT" ]; then
    SUCCESS=$(echo "$METRICS_DICT" | grep -oP "success_once': array\(\K[0-9.]+")
    RETURN=$(echo "$METRICS_DICT" | grep -oP "'eval/return': array\(\K[0-9.]+")
    EP_LEN=$(echo "$METRICS_DICT" | grep -oP "episode_len': array\(\K[0-9.]+")
    REWARD=$(echo "$METRICS_DICT" | grep -oP "'eval/reward': array\(\K[0-9e.+-]+")
    NUM_TRAJ=$(echo "$METRICS_DICT" | grep -oP "num_trajectories': \K[0-9]+")
else
    # Fallback: wandb summary format (filter out chart symbols like ▁)
    SUCCESS=$(grep "eval/success_once" "$LOG_DIR/eval.log" 2>/dev/null | grep "wandb:" | grep -E "[0-9]\.[0-9]" | tail -1 | awk '{print $NF}')
    RETURN=$(grep "eval/return " "$LOG_DIR/eval.log" 2>/dev/null | grep "wandb:" | grep -E "[0-9]\.[0-9]" | tail -1 | awk '{print $NF}')
    EP_LEN=$(grep "eval/episode_len" "$LOG_DIR/eval.log" 2>/dev/null | grep "wandb:" | grep -E "[0-9]\.[0-9]" | tail -1 | awk '{print $NF}')
    REWARD=$(grep "eval/reward " "$LOG_DIR/eval.log" 2>/dev/null | grep "wandb:" | grep -E "[0-9]" | tail -1 | awk '{print $NF}')
    NUM_TRAJ=$(grep "eval/num_trajectories" "$LOG_DIR/eval.log" 2>/dev/null | grep "wandb:" | grep -E "[0-9]" | tail -1 | awk '{print $NF}')
fi

if [ -n "$SUCCESS" ]; then
    echo "$STEP,$EVAL_TYPE,$SUCCESS,$RETURN,$EP_LEN,$REWARD,$NUM_TRAJ,$ELAPSED" >> "$CSV_FILE"
    echo "RESULT: step=$STEP type=$EVAL_TYPE success=$SUCCESS time=${ELAPSED}s"
else
    echo "FAILED: step=$STEP type=$EVAL_TYPE time=${ELAPSED}s"
fi
