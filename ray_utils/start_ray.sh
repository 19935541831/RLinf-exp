#!/bin/bash
# Start Ray cluster with IPv6 support.
# Auto-detects Arnold/Merlin env vars. Works for both IPv4 and IPv6-only machines.
#
# Usage:
#   bash start_ray.sh                                  # auto (Arnold env)
#   RANK=0 bash start_ray.sh                           # head, manual
#   RANK=1 HEAD_IP=<head_ipv6> bash start_ray.sh       # worker, manual
#
# Env vars (all optional if Arnold env is present):
#   RANK / HEAD_IP / RAY_PORT (default 6379) / VENV_DIR (default /opt/tiger/rlinf_env)

set -eo pipefail

# Activate venv so we use the correct ray/python
VENV_DIR="${VENV_DIR:-/tmp/rlinf_env}"
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
    echo "[start_ray] Activated venv: $VENV_DIR (ray=$(which ray))"
else
    echo "[start_ray] WARNING: venv not found at $VENV_DIR, using system ray=$(which ray)"
fi

SCRIPT_PATH="$(cd -- "${BASH_SOURCE[0]%/*}" && pwd)"
REPO_PATH="$(dirname "$SCRIPT_PATH")"
RAY_HEAD_IP_FILE="$REPO_PATH/ray_utils/ray_head_ip.txt"
RAY_PORT="${RAY_PORT:-6379}"

is_ipv6() { [[ "$1" == *:* ]]; }

bracket_if_ipv6() {
    if is_ipv6 "$1"; then echo "[${1}]"; else echo "$1"; fi
}

get_local_ip() {
    local ip="${MY_HOST_IPV6:-${BYTED_HOST_IPV6:-}}"
    if [ -n "$ip" ]; then echo "$ip"; return; fi
    ip=$(ip -6 addr show scope global 2>/dev/null \
         | awk '/inet6/{sub(/\/.*/, "", $2); print $2; exit}')
    if [ -n "$ip" ]; then echo "$ip"; return; fi
    hostname -I | awk '{print $1}'
}

# Auto-detect rank: RANK > ARNOLD_ID > METIS_TASK_INDEX
if [ -z "$RANK" ]; then
    RANK="${ARNOLD_ID:-${METIS_TASK_INDEX:-}}"
    if [ -z "$RANK" ]; then
        echo "[start_ray] ERROR: Set RANK, ARNOLD_ID, or METIS_TASK_INDEX."; exit 1
    fi
fi

LOCAL_IP="$(get_local_ip)"
HEAD_IP="${HEAD_IP:-${ARNOLD_WORKER_0_HOST:-${METIS_WORKER_0_HOST:-}}}"

# RLinf & comms env vars
export RLINF_NODE_RANK="$RANK"
if is_ipv6 "$LOCAL_IP"; then
    for var in RLINF_COMM_NET_DEVICES NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME; do
        export "$var"="${!var:-eth0}"
    done
fi

cat <<EOF
[start_ray] RANK=$RANK  IP=$LOCAL_IP  HEAD=${HEAD_IP:-<tbd>}  PORT=$RAY_PORT
            NCCL_IF=${NCCL_SOCKET_IFNAME:-<n/a>}  GLOO_IF=${GLOO_SOCKET_IFNAME:-<n/a>}
EOF

ray stop --force 2>/dev/null || true

if [ "$RANK" -eq 0 ]; then
    echo "[start_ray] Starting HEAD on ${LOCAL_IP}:${RAY_PORT} ..."
    ray start --head --port="$RAY_PORT" --node-ip-address="$LOCAL_IP"
    echo "$LOCAL_IP" > "$RAY_HEAD_IP_FILE"
else
    # Resolve head IP from shared file if not already known
    if [ -z "$HEAD_IP" ]; then
        echo "[start_ray] Waiting for head IP from $RAY_HEAD_IP_FILE ..."
        for ((_i=1; _i<=360; _i++)); do
            [ -f "$RAY_HEAD_IP_FILE" ] && HEAD_IP="$(cat "$RAY_HEAD_IP_FILE")" && [ -n "$HEAD_IP" ] && break
            sleep 1
        done
        [ -z "$HEAD_IP" ] && echo "[start_ray] ERROR: Timed out." && exit 1
    fi
    echo "[start_ray] Starting WORKER, connecting to $(bracket_if_ipv6 "$HEAD_IP"):$RAY_PORT ..."
    ray start --address="$(bracket_if_ipv6 "$HEAD_IP"):$RAY_PORT" --node-ip-address="$LOCAL_IP"
fi

echo "[start_ray] Done (RANK=$RANK, IP=$LOCAL_IP)."
ray status 2>/dev/null || true
