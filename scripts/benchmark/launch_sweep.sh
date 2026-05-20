#!/bin/bash
set -e

BATCH_MODE=${1:?Usage: $0 <batch-mode>  e.g. single_one or coin}

SMALL_MODEL_NAMES="Llama-1B Qwen-1B"
LARGE_MODEL_NAMES="Llama-8B Qwen-8B"
LR_TO_TEST="1e-5 3e-5 5e-5 7e-5 9e-5 1e-4"

EXTRA_ARGS=("batch_mode=${BATCH_MODE} run_test_after_training=0 max_steps_per_epoch=2000")

if [ "$BATCH_MODE" = "coin" ]; then
    EXTRA_ARGS+=("template_mode=majority")
fi

# Each run needs only one GPU again it would make sense here if we could run them in parallel. Just copy the command into the correct sbatch etc. file

for MODEL_NAME in $SMALL_MODEL_NAMES; do
    for lr in $LR_TO_TEST; do
        JOB_NAME="sweep-${BATCH_MODE}-${MODEL_NAME}-${lr}"
        tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name="${MODEL_NAME}" run_name="${JOB_NAME}" optimizer.lr="${lr}" "${EXTRA_ARGS[@]}"
    done
done

EXTRA_ARGS_LARGE=("${EXTRA_ARGS[@]}" "lora=1")
for MODEL_NAME in $LARGE_MODEL_NAMES; do
    for lr in $LR_TO_TEST; do
        JOB_NAME="sweep-${BATCH_MODE}-${MODEL_NAME}-${lr}"
        tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name="${MODEL_NAME}" run_name="${JOB_NAME}" optimizer.lr="${lr}" "${EXTRA_ARGS_LARGE[@]}"
    done
done

