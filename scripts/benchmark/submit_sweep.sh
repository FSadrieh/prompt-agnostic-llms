#!/bin/bash
# Submits one qsub job per row in the sweep matrix (4 models x 2 modes x 6 LRs = 48 tasks).
# TASK_INDEX is passed via -v so PBS array jobs are not needed.
#
# Usage:
#   bash scripts/benchmark/submit_sweep.sh           # all 48 tasks
#   bash scripts/benchmark/submit_sweep.sh 1         # task 1 only (for testing)
#   bash scripts/benchmark/submit_sweep.sh 1 6       # tasks 1 through 6

set -euo pipefail

FIRST_TASK=${1:-1}
LAST_TASK=${2:-48}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/sweep_qsub_array.sh"

for i in $(seq "$FIRST_TASK" "$LAST_TASK"); do
    echo "Submitting sweep task ${i} ..."
    qsub -v TASK_INDEX="${i}" "${JOB_SCRIPT}"
done
