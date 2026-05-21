#!/bin/sh
#PBS -q rt_HF
#PBS -l select=1
#PBS -l walltime=3:00:00
#PBS -P gcg51557
#PBS -S /bin/bash

# Do not submit directly — use submit_sweep.sh which sets TASK_INDEX via -v.
# Dry-run: TASK_INDEX=1 DRY_RUN=1 ./sweep_qsub_array.sh

if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
    module load cuda/12.6/12.6.1
fi

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "${SCRIPT_DIR}/../.." && pwd)
DRY_RUN=${DRY_RUN:-0}
TASK_INDEX=${PBS_ARRAY_INDEX:-${PBS_ARRAYID:-${PBS_ARRAY_ID:-${TASK_INDEX:-}}}}

if [ -n "${PBS_O_WORKDIR:-}" ]; then
    cd "${PBS_O_WORKDIR}"
else
    cd "${PROJECT_ROOT}"
fi

if [ -f ".venv/bin/activate" ]; then
    . ".venv/bin/activate"
fi

# Matrix: MODEL_NAME | BATCH_MODE | LR | IS_LARGE (1 = add lora=1)
# 4 models x 2 batch_modes x 6 LRs = 48 tasks
RUN_MATRIX=$(cat <<'EOF'
Llama-1B|single_one|1e-5|0
Llama-1B|single_one|3e-5|0
Llama-1B|single_one|5e-5|0
Llama-1B|single_one|7e-5|0
Llama-1B|single_one|9e-5|0
Llama-1B|single_one|1e-4|0
Llama-1B|coin|1e-5|0
Llama-1B|coin|3e-5|0
Llama-1B|coin|5e-5|0
Llama-1B|coin|7e-5|0
Llama-1B|coin|9e-5|0
Llama-1B|coin|1e-4|0
Qwen-1B|single_one|1e-5|0
Qwen-1B|single_one|3e-5|0
Qwen-1B|single_one|5e-5|0
Qwen-1B|single_one|7e-5|0
Qwen-1B|single_one|9e-5|0
Qwen-1B|single_one|1e-4|0
Qwen-1B|coin|1e-5|0
Qwen-1B|coin|3e-5|0
Qwen-1B|coin|5e-5|0
Qwen-1B|coin|7e-5|0
Qwen-1B|coin|9e-5|0
Qwen-1B|coin|1e-4|0
Llama-8B|single_one|1e-5|1
Llama-8B|single_one|3e-5|1
Llama-8B|single_one|5e-5|1
Llama-8B|single_one|7e-5|1
Llama-8B|single_one|9e-5|1
Llama-8B|single_one|1e-4|1
Llama-8B|coin|1e-5|1
Llama-8B|coin|3e-5|1
Llama-8B|coin|5e-5|1
Llama-8B|coin|7e-5|1
Llama-8B|coin|9e-5|1
Llama-8B|coin|1e-4|1
Qwen-8B|single_one|1e-5|1
Qwen-8B|single_one|3e-5|1
Qwen-8B|single_one|5e-5|1
Qwen-8B|single_one|7e-5|1
Qwen-8B|single_one|9e-5|1
Qwen-8B|single_one|1e-4|1
Qwen-8B|coin|1e-5|1
Qwen-8B|coin|3e-5|1
Qwen-8B|coin|5e-5|1
Qwen-8B|coin|7e-5|1
Qwen-8B|coin|9e-5|1
Qwen-8B|coin|1e-4|1
EOF
)

if [ -z "$TASK_INDEX" ]; then
    printf '%s\n' "Error: no array index found. Submit with qsub so PBS_ARRAY_INDEX is set, or pass TASK_INDEX=<n> for a local dry run." >&2
    printf '%s\n' "PBS-related env vars present:" >&2
    env | grep -i pbs | sort >&2 || true
    exit 1
fi

RUN_SPEC=$(printf '%s\n' "$RUN_MATRIX" | sed -n "${TASK_INDEX}p")
if [ -z "$RUN_SPEC" ]; then
    printf '%s\n' "Error: TASK_INDEX ${TASK_INDEX} is out of range for the 48 configured runs." >&2
    exit 1
fi

IFS='|' read -r MODEL_NAME BATCH_MODE LR IS_LARGE <<EOF
$RUN_SPEC
EOF

JOB_NAME="sweep-${BATCH_MODE}-${MODEL_NAME}-${LR}"

set -- model_name="${MODEL_NAME}" run_name="${JOB_NAME}" batch_mode="${BATCH_MODE}" \
       optimizer.lr="${LR}" run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500

if [ "$IS_LARGE" = "1" ]; then
    set -- "$@" lora=1
fi

if [ "$BATCH_MODE" = "coin" ]; then
    set -- "$@" template_mode=majority
fi

printf 'Array task %s launching %s\n' "$TASK_INDEX" "$JOB_NAME"

if [ "$DRY_RUN" = "1" ]; then
    printf '+'
    for arg in tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml "$@"; do
        printf ' %s' "$arg"
    done
    printf '\n'
    exit 0
fi

if ! command -v tune >/dev/null 2>&1; then
    printf '%s\n' "Error: 'tune' was not found in PATH. Activate the project environment before submitting." >&2
    exit 1
fi

exec tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml "$@"
