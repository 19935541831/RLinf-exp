#!/bin/bash
# dispatch_eval.sh - Dispatch evals to a machine, one SSH per ckpt
# Usage: bash dispatch_eval.sh <machine_id> <wm|sim> <step1> <step2> ...

MACHINE="${1:?Usage: bash dispatch_eval.sh <machine_id> <wm|sim> <step1> ...}"
EVAL_TYPE="${2}"
shift 2
STEPS=("$@")

echo "=== Dispatching ${EVAL_TYPE} eval to ${MACHINE}: steps ${STEPS[*]} ==="

DONE=0
FAIL=0

for STEP in "${STEPS[@]}"; do
    echo ""
    echo ">>> [$(date '+%H:%M:%S')] Starting ${EVAL_TYPE} step ${STEP} on ${MACHINE}"

    # Run eval via SSH - capture full output to temp file for exit code check
    TMPLOG="/tmp/dispatch_${MACHINE}_${EVAL_TYPE}_${STEP}.log"
    mlx worker login "$MACHINE" -- "bash /mnt/hdfs/__MERLIN_USER_DIR__/devbox/RLinf/scripts/eval/run_one_eval.sh ${EVAL_TYPE} ${STEP}" > "$TMPLOG" 2>&1
    EXIT_CODE=$?

    # Show last lines
    tail -5 "$TMPLOG"

    # Check if RESULT line exists (actual eval success indicator)
    if grep -q "^RESULT:" "$TMPLOG"; then
        echo ">>> [$(date '+%H:%M:%S')] Step ${STEP} ${EVAL_TYPE} on ${MACHINE}: SUCCESS"
        DONE=$((DONE + 1))
    else
        echo ">>> [$(date '+%H:%M:%S')] Step ${STEP} ${EVAL_TYPE} on ${MACHINE}: FAILED (exit=$EXIT_CODE)"
        FAIL=$((FAIL + 1))
        # Retry once
        echo ">>> Retrying step ${STEP}..."
        mlx worker login "$MACHINE" -- "bash /mnt/hdfs/__MERLIN_USER_DIR__/devbox/RLinf/scripts/eval/run_one_eval.sh ${EVAL_TYPE} ${STEP}" > "$TMPLOG" 2>&1
        tail -5 "$TMPLOG"
        if grep -q "^RESULT:" "$TMPLOG"; then
            echo ">>> [$(date '+%H:%M:%S')] Step ${STEP} ${EVAL_TYPE} on ${MACHINE}: RETRY SUCCESS"
            DONE=$((DONE + 1))
            FAIL=$((FAIL - 1))
        else
            echo ">>> [$(date '+%H:%M:%S')] Step ${STEP} ${EVAL_TYPE} on ${MACHINE}: RETRY FAILED"
        fi
    fi
done

echo ""
echo "=== ${MACHINE} complete: ${DONE} success, ${FAIL} failed ==="
