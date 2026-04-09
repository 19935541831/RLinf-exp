#!/bin/bash
# setup_venv.sh - Create venv via official installer, verify, then tar.gz
set -eo pipefail

export http_proxy=http://bj-rd-proxy.byted.org:3128
export https_proxy=http://bj-rd-proxy.byted.org:3128
export HF_ENDPOINT=https://hf-mirror.com
export REPO_PATH="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/RLinf"

VENV_DIR="/tmp/rlinf_venv"
TAR_PATH="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/rlinf_venv.tar.gz"

echo "============================================"
echo "  Setup RLinf venv (official installer)"
echo "============================================"

# Clean old venv if exists
rm -rf "$VENV_DIR"

# Run official installer
cd "$REPO_PATH"
bash requirements/install.sh embodied \
    --model openvla-oft \
    --env wan \
    --venv "$VENV_DIR" \
    --use-mirror

echo ""
echo "=== Activating venv ==="
source "$VENV_DIR/bin/activate"

echo "=== Quick verify ==="
python -c "import torch; print('torch=' + torch.__version__)"
python -c "import transformers; print('transformers=' + transformers.__version__)"
python -c "import flash_attn; print('flash_attn=' + flash_attn.__version__)"
python -c "import diffsynth; print('diffsynth OK')"
python -c "import prismatic; print('prismatic OK')"
python -c "import libero; print('libero OK')"
python -c "import ray; print('ray=' + ray.__version__)"

echo ""
echo "=== Configure LIBERO paths ==="
LIBERO_PKG_DIR=$(pip show libero 2>/dev/null | grep Location | awk '{print $2}')
LIBERO_PKG_DIR="${LIBERO_PKG_DIR}/libero/libero"
if [ -d "${LIBERO_PKG_DIR}/init_files" ]; then
    mkdir -p ~/.libero
    cat > ~/.libero/config.yaml << CFGEOF
benchmark_root: ${LIBERO_PKG_DIR}
bddl_files: ${LIBERO_PKG_DIR}/bddl_files
init_states: ${LIBERO_PKG_DIR}/init_files
datasets: ${LIBERO_PKG_DIR}/datasets
assets: ${LIBERO_PKG_DIR}/assets
CFGEOF
    echo "Created ~/.libero/config.yaml"
fi

echo ""
echo "=== Tar venv ==="
cd /tmp
tar czf "$TAR_PATH" rlinf_venv/
echo "Saved to $TAR_PATH ($(du -sh "$TAR_PATH" | cut -f1))"

echo ""
echo "============================================"
echo "  Done! To use on new machine:"
echo "    tar xzf $TAR_PATH -C /tmp/"
echo "    source /tmp/rlinf_venv/bin/activate"
echo "============================================"


# bash requirements/install.sh embodied --model openvla-oft --env wan --venv /tmp/rlinf_venv --use-mirror 
