#!/bin/bash
# Submits one qsub job per (model, lr) combination for the LR sweep.
# Each job runs sweep_qsub_array.sh with TASK_INDEX and BATCH_MODE set via -v.
#
# Usage:
#   bash scripts/benchmark/submit_sweep.sh <batch_mode>           # all 24 tasks
#   bash scripts/benchmark/submit_sweep.sh <batch_mode> 1        # task 1 only (for testing)
#   bash scripts/benchmark/submit_sweep.sh <batch_mode> 1 6      # tasks 1 through 6
#
# Examples:
#   bash scripts/benchmark/submit_sweep.sh single_one
#   bash scripts/benchmark/submit_sweep.sh coin 1 1

set -euo pipefail

BATCH_MODE=${1:?Usage: $0 <batch_mode> [first_task] [last_task]   e.g. $0 single_one}
FIRST_TASK=${2:-1}
LAST_TASK=${3:-24}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/sweep_qsub_array.sh"

for i in $(seq "$FIRST_TASK" "$LAST_TASK"); do
    echo "Submitting sweep task ${i} (BATCH_MODE=${BATCH_MODE}) ..."
    qsub -v TASK_INDEX="${i}",BATCH_MODE="${BATCH_MODE}" "${JOB_SCRIPT}"
done

