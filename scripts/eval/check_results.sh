#!/bin/bash
# Check which eval results exist on this machine
for type in sim wm; do
    echo "=== $type ==="
    for s in 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150 160 170 180 190 200 210 220 230 240 250 260; do
        LOG="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/RLinf/logs/batch-eval-${type}/step_${s}/eval.log"
        if [ -f "$LOG" ]; then
            RESULT=$(grep "eval/success_once" "$LOG" 2>/dev/null | tail -1)
            if [ -n "$RESULT" ]; then
                SUCCESS=$(echo "$RESULT" | grep -oP "success_once': array\(\K[0-9.]+")
                echo "  step $s: success=$SUCCESS"
            else
                echo "  step $s: log exists but no result yet"
            fi
        fi
    done
done
