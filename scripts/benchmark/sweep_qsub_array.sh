#!/bin/sh
#PBS -q rt_HF
#PBS -l select=1
#PBS -l walltime=3:00:00
#PBS -P gcg51557
#PBS -S /bin/bash

# Do not submit directly — use submit_sweep.sh which sets FIRST_TASK/LAST_TASK via -v.
# Dry-run: FIRST_TASK=1 LAST_TASK=8 DRY_RUN=1 ./sweep_qsub_array.sh

if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
    module load cuda/12.6/12.6.1
fi

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "${SCRIPT_DIR}/../.." && pwd)
DRY_RUN=${DRY_RUN:-0}
FIRST_TASK=${FIRST_TASK:-1}
LAST_TASK=${LAST_TASK:-8}

if [ -n "${PBS_O_WORKDIR:-}" ]; then
    cd "${PBS_O_WORKDIR}"
else
    cd "${PROJECT_ROOT}"
fi

if [ -f ".venv/bin/activate" ]; then
    . ".venv/bin/activate"
fi

if ! command -v tune >/dev/null 2>&1; then
    printf '%s\n' "Error: 'tune' was not found in PATH. Activate the project environment before submitting." >&2
    exit 1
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

gpu=0
for TASK_INDEX in $(seq "$FIRST_TASK" "$LAST_TASK"); do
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
        set -- "$@" lora=1 train_micro_batch_size=32
        NUMGPU=2
    else
        NUMGPU=1
    fi

    if [ "$BATCH_MODE" = "coin" ]; then
        set -- "$@" template_mode=majority
    fi

    printf 'Task %s → GPU %s: %s\n' "$TASK_INDEX" "$gpu" "$JOB_NAME"

    if [ "$DRY_RUN" = "1" ]; then
        printf '+ CUDA_VISIBLE_DEVICES=%s tune run --nnodes 1 --nproc-per-node ${NUMGPU} src/baselines/baseline_trainer.py --config cfgs/base_config.yaml %s\n' "$gpu" "$*"
    else
        CUDA_VISIBLE_DEVICES=$gpu tune run --nnodes 1 --nproc-per-node $NUMGPU src/baselines/baseline_trainer.py --config cfgs/base_config.yaml "$@" &
    fi

    gpu=$((gpu + 1))
done

if [ "$DRY_RUN" = "0" ]; then
    wait
fi
