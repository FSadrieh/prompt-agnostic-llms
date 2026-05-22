#!/bin/bash
# Submits one qsub job per (model, batch_mode) combination.
# Each job runs launch_runs_qsub_array.sh with TASK_INDEX set via -v.
#
# Usage:
#   ./scripts/benchmark/submit_runs.sh          # submit all 20 tasks
#   ./scripts/benchmark/submit_runs.sh 1        # submit task 1 only (for testing)
#   ./scripts/benchmark/submit_runs.sh 1 5      # submit tasks 1 through 5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/launch_runs_qsub_array.sh"

FIRST_TASK=${1:-1}
LAST_TASK=${2:-20}

for i in $(seq "$FIRST_TASK" "$LAST_TASK"); do
    echo "Submitting task ${i} ..."
    qsub -v RTYPE=rt_HF,TASK_INDEX="${i}" "${JOB_SCRIPT}"
done

