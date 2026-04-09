#!/bin/bash
# deploy_venv.sh - Deploy pre-built venv on a new machine
# Usage: bash deploy_venv.sh
# Steps: untar venv → setup LIBERO → patch Ray
set -eo pipefail

VENV="/tmp/rlinf_venv"
# __MERLIN_USER_DIR__
TAR="/mnt/hdfs/zhufangqi/devbox/rlinf_venv.tar.gz"

# 1. Untar venv
if [ -f "$VENV/bin/python" ]; then
    echo "Venv already exists at $VENV, skipping extract"
else
    echo "Extracting venv..."
    tar xzf "$TAR" -C /tmp/
    echo "Done"
fi

source "$VENV/bin/activate"

# 2. LIBERO: copy data dirs to site-packages (Ray workers resolve there)
SP="$VENV/lib/python3.11/site-packages/libero/libero"
ED="$VENV/libero/libero/libero"
mkdir -p "$SP"
for D in init_files bddl_files assets; do
    [ -d "$SP/$D" ] || cp -r "$ED/$D" "$SP/$D" 2>/dev/null && echo "Copied $D"
done

# LIBERO config
LIBERO_PKG=$($VENV/bin/pip show libero 2>/dev/null | grep Location | awk '{print $2}')
mkdir -p ~/.libero
cat > ~/.libero/config.yaml << EOF
benchmark_root: ${LIBERO_PKG}/libero/libero
bddl_files: ${LIBERO_PKG}/libero/libero/bddl_files
init_states: ${LIBERO_PKG}/libero/libero/init_files
datasets: ${LIBERO_PKG}/libero/libero/datasets
assets: ${LIBERO_PKG}/libero/libero/assets
EOF
echo "LIBERO config written"

# # 3. Patch Ray: wrap psutil.Process().parents() to handle missing /proc
# python3 -c "
# import os, site
# for sp in site.getsitepackages() + [site.getusersitepackages()]:
#     p = os.path.join(sp, 'ray/_private/runtime_env/uv_runtime_env_hook.py')
#     if not os.path.exists(p):
#         continue
#     code = open(p).read()
#     if 'NO_PROC_PATCH' in code:
#         print('Ray already patched'); break
#     old = '    parents = psutil.Process().parents()'
#     if old not in code:
#         print('Ray patch pattern not found, skipping'); break
#     new = '    try:  # NO_PROC_PATCH\n        parents = psutil.Process().parents()\n    except Exception:\n        return None'
#     open(p, 'w').write(code.replace(old, new))
#     print('Ray patched: ' + p); break
# else:
#     print('Ray uv_runtime_env_hook.py not found, skipping')
# "

# echo ""
echo "Deploy complete. Verify with: bash check_env.sh"
