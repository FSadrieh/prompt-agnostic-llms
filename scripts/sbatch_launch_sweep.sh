#!/bin/bash
set -e

BATCH_MODE=${1:?Usage: $0 <batch-mode>  e.g. single_one or coin}

SMALL_MODEL_NAMES="Llama-1B Qwen-1B"
LARGE_MODEL_NAMES="Llama-8B Qwen-8B"

EXTRA_ARGS=("batch_mode=${BATCH_MODE} run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500")

if [ "$BATCH_MODE" = "coin" ]; then
    EXTRA_ARGS+=("template_mode=majority")
fi

for MODEL_NAME in $SMALL_MODEL_NAMES; do
    JOB_NAME="sweep-${BATCH_MODE}-${MODEL_NAME}"
    sbatch --job-name="$JOB_NAME" slurm/sbatch/sweep.slurm "${MODEL_NAME}" "${EXTRA_ARGS[@]}"
done

EXTRA_ARGS_LARGE=("${EXTRA_ARGS[@]}" "lora=1 train_micro_batch_size=32")
for MODEL_NAME in $LARGE_MODEL_NAMES; do
    JOB_NAME="sweep-${BATCH_MODE}-${MODEL_NAME}"
    sbatch --job-name="$JOB_NAME" slurm/sbatch/sweep.slurm "${MODEL_NAME}" "${EXTRA_ARGS_LARGE[@]}"
done

