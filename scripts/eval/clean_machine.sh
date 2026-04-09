#!/bin/bash
source /tmp/rlinf_venv/bin/activate 2>/dev/null
ray stop --force 2>/dev/null
pkill -f raylet 2>/dev/null
pkill -f "ray::" 2>/dev/null
rm -f /home/tiger/.libero/.config_lock 2>/dev/null
echo "cleaned"
