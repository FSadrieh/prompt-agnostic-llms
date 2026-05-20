#!/bin/bash
set -e

SMALL_MODEL_NAMES="Llama-1B Qwen-1B"
LARGE_MODEL_NAMES="Llama-8B Qwen-8B"

BATCH_MODES="single_one single_all_random single_one_template_per_batch single_all_templates_per_batch coin"

get_lr() {
    local MODEL="$1"
    local METHOD="$2"
    local LR=""

    case "$MODEL" in
        Llama-1B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="" ;;
                coin) LR="" ;;
            esac
            ;;
        Qwen-1B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="" ;;
                coin) LR="" ;;
            esac
            ;;
        Llama-8B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="" ;;
                coin) LR="" ;;
            esac
            ;;
        Qwen-8B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="" ;;
                coin) LR="" ;;
            esac
            ;;
    esac

    echo "$LR"
}

for MODEL_NAME in $SMALL_MODEL_NAMES; do
    for BATCH_MODE in $BATCH_MODES; do
        JOB_NAME="${MODEL_NAME}-${BATCH_MODE}"
        EXTRA_ARGS=("batch_mode=${BATCH_MODE}")
        if [ "$BATCH_MODE" = "coin" ]; then
            EXTRA_ARGS+=("template_mode=majority")
        fi
        lr=$(get_lr "$MODEL_NAME" "$BATCH_MODE")
        LR_ARG=()
        if [ -n "$lr" ]; then
            LR_ARG=("optimizer.lr=${lr}")
        fi
        echo tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name="${MODEL_NAME}" run_name="${JOB_NAME}" "${LR_ARG[@]}" "${EXTRA_ARGS[@]}"
    done
done

for MODEL_NAME in $LARGE_MODEL_NAMES; do
    for BATCH_MODE in $BATCH_MODES; do
        JOB_NAME="${MODEL_NAME}-${BATCH_MODE}"
        EXTRA_ARGS=("batch_mode=${BATCH_MODE}" "lora=1")
        if [ "$BATCH_MODE" = "coin" ]; then
            EXTRA_ARGS+=("template_mode=majority")
        fi
        lr=$(get_lr "$MODEL_NAME" "$BATCH_MODE")
        LR_ARG=()
        if [ -n "$lr" ]; then
            LR_ARG=("optimizer.lr=${lr}")
        fi
        echo tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name="${MODEL_NAME}" run_name="${JOB_NAME}" "${LR_ARG[@]}" "${EXTRA_ARGS[@]}"
    done
done
