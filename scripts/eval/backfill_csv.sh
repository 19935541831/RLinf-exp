#!/bin/bash
# backfill_csv.sh - Extract results from existing eval logs and write to CSV
CSV="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/RLinf/logs/eval_results.csv"
BASE="/mnt/hdfs/__MERLIN_USER_DIR__/devbox/RLinf/logs/batch-eval"

for type in sim wm; do
    for s in 0 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150 160 170 180 190 200 210 220 230 240 250 260; do
        # Skip if already in CSV
        if grep -q "^${s},${type}," "$CSV" 2>/dev/null; then
            continue
        fi

        LOG="${BASE}-${type}/step_${s}/eval.log"
        if [ ! -f "$LOG" ]; then
            continue
        fi

        # Try Python dict format
        METRICS=$(grep "eval/success_once.*array" "$LOG" 2>/dev/null | tail -1)
        if [ -n "$METRICS" ]; then
            SUCCESS=$(echo "$METRICS" | grep -oP "success_once': array\(\K[0-9.]+")
            RETURN=$(echo "$METRICS" | grep -oP "'eval/return': array\(\K[0-9.]+")
            EP_LEN=$(echo "$METRICS" | grep -oP "episode_len': array\(\K[0-9.]+")
            REWARD=$(echo "$METRICS" | grep -oP "'eval/reward': array\(\K[0-9e.+-]+")
            NUM_TRAJ=$(echo "$METRICS" | grep -oP "num_trajectories': \K[0-9]+")
        else
            # Fallback: wandb summary
            SUCCESS=$(grep "eval/success_once" "$LOG" 2>/dev/null | grep "wandb:.*Run summary" -A 20 | grep success_once | tail -1 | awk '{print $NF}')
            if [ -z "$SUCCESS" ]; then
                SUCCESS=$(grep "wandb:.*eval/success_once" "$LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
            fi
            RETURN=$(grep "wandb:.*eval/return " "$LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
            EP_LEN=$(grep "wandb:.*eval/episode_len" "$LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
            REWARD=$(grep "wandb:.*eval/reward " "$LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
            NUM_TRAJ=$(grep "wandb:.*eval/num_trajectories" "$LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
        fi

        if [ -n "$SUCCESS" ] && [ "$SUCCESS" != "▁" ]; then
            echo "$s,$type,$SUCCESS,$RETURN,$EP_LEN,$REWARD,$NUM_TRAJ,0" >> "$CSV"
            echo "Backfilled: step=$s type=$type success=$SUCCESS"
        fi
    done
done
echo "Done. CSV lines: $(wc -l < "$CSV")"
