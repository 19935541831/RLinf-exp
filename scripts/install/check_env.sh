#!/bin/bash
# check_env.sh - Verify environment for OpenVLA-OFT + WAN world model training
# Usage: bash check_env.sh [venv_dir]

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${1:-/tmp/rlinf_venv}"
PRETRAINED_DIR="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/pretrained_models"

echo "============================================"
echo "  OpenVLA-OFT + WAN Environment Check"
echo "============================================"

# 1. Venv
echo ""
echo "--- Virtual Environment ---"
if [ -d "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
    echo -e "\033[32m[PASS]\033[0m venv: $VENV_DIR"
    source "$VENV_DIR/bin/activate"
else
    echo -e "\033[31m[FAIL]\033[0m venv not found at $VENV_DIR"
    echo "  Run: bash deploy_venv.sh"
    exit 1
fi

# 2. Python + GPU + all packages in one shot
echo ""
timeout 90 python3 << 'PYEOF'
import sys

PASS = 0
FAIL = 0
WARN = 0

def green(msg):
    global PASS; PASS += 1; print(f"\033[32m[PASS]\033[0m {msg}")
def red(msg):
    global FAIL; FAIL += 1; print(f"\033[31m[FAIL]\033[0m {msg}")
def yellow(msg):
    global WARN; WARN += 1; print(f"\033[33m[WARN]\033[0m {msg}")

# Python version
print("--- Python ---")
v = sys.version_info
if v[:2] >= (3, 11):
    green(f"Python {v.major}.{v.minor}.{v.micro}")
else:
    yellow(f"Python {v.major}.{v.minor}.{v.micro} (expected 3.11+)")

# GPU & CUDA
print("\n--- GPU & CUDA ---")
try:
    import torch
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        green(f"torch={torch.__version__}, CUDA={torch.version.cuda}, GPUs={n}")
        for i in range(min(n, 4)):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        red("PyTorch CUDA not available")
except Exception as e:
    red(f"torch: {e}")

# Key dependencies
print("\n--- Key Dependencies ---")
pkgs = [
    ("flash_attn",   "flash_attn"),
    ("transformers", "transformers"),
    ("diffsynth",    "diffsynth"),
    ("prismatic",    "prismatic"),
    ("ray",          "ray"),
    ("hydra",        "hydra"),
    ("safetensors",  "safetensors"),
    ("deepspeed",    "deepspeed"),
]
for name, imp in pkgs:
    try:
        mod = __import__(imp)
        ver = getattr(mod, "__version__", "ok")
        green(f"{name} ({ver})")
    except Exception:
        red(f"{name} not installed")

# Pretrained models
import os
print("\n--- Pretrained Models ---")
pretrained = os.environ.get("PRETRAINED_DIR", "/mnt/hdfs/__MERLIN_USER_DIR__/devbox/pretrained_models")

vla_dir = os.path.join(pretrained, "Openvla-oft-SFT-libero-spatial-traj1")
if any(f.endswith(".safetensors") for f in os.listdir(vla_dir)) if os.path.isdir(vla_dir) else False:
    green(f"VLA model: {vla_dir}")
else:
    red(f"VLA model not found: {vla_dir}")

wan_dir = os.path.join(pretrained, "RLinf-Wan-Libero-Spatial")
if os.path.isfile(os.path.join(wan_dir, "model-00001.safetensors")):
    green(f"WAN model: {wan_dir}")
else:
    red(f"WAN model not found: {wan_dir}")

# Summary
print(f"\n============================================")
print(f"  Summary: {PASS} passed, {FAIL} failed, {WARN} warnings")
print(f"============================================")
if FAIL > 0:
    print("Fix failures before training.")
    sys.exit(1)
else:
    print("Environment ready!")
PYEOF

if [ $? -ne 0 ]; then
    echo -e "\033[31m[FAIL]\033[0m Python check timed out or crashed"
    exit 1
fi
