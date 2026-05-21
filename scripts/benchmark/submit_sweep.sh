#!/bin/bash
# Submits 6 qsub jobs, each running 8 sweep tasks in parallel across all 8 GPUs on the node.
# Total: 4 models x 2 batch_modes x 6 LRs = 48 tasks, grouped into 6 x 8.
#
# Usage:
#   bash scripts/benchmark/submit_sweep.sh        # all 6 jobs (48 tasks)
#   bash scripts/benchmark/submit_sweep.sh 1 1    # first job only (tasks 1-8, for testing)

set -euo pipefail

TASKS_PER_JOB=8
TOTAL_TASKS=48

FIRST_JOB=${1:-1}
LAST_JOB=${2:-$((TOTAL_TASKS / TASKS_PER_JOB))}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="${SCRIPT_DIR}/sweep_qsub_array.sh"

for job in $(seq "$FIRST_JOB" "$LAST_JOB"); do
    first=$(( (job - 1) * TASKS_PER_JOB + 1 ))
    last=$(( job * TASKS_PER_JOB ))
    printf 'Submitting job %s (tasks %s-%s) ...\n' "$job" "$first" "$last"
    qsub -v FIRST_TASK="${first}",LAST_TASK="${last}" "${JOB_SCRIPT}"
done
