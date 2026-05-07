#!/bin/bash
set -e

MODEL=${1:?Usage: $0 <model-name>  e.g. Llama-1B or Qwen-1B}
MODE=${2:-train}

LARGE_MODEL_ARGS=""
if [ "$MODEL" = "Llama-8B" ] || [ "$MODEL" = "Qwen-8B" ]; then
    LARGE_MODEL_ARGS="train_micro_batch_size=8 gradient_accumulation_steps=8 val_batch_size=64 lora=1"
fi

if [ "$MODE" = "train" ]; then
    sbatch --job-name "${MODEL}-single"     slurm/sbatch/train.slurm      "${MODEL}" gradient_aggregation_type=single template_idx=0 $LARGE_MODEL_ARGS
    sbatch --job-name "${MODEL}-single-all" slurm/sbatch/train.slurm      "${MODEL}" gradient_aggregation_type=single single_mode=1 $LARGE_MODEL_ARGS
    sbatch --job-name "${MODEL}-mean"      slurm/sbatch/train.slurm      "${MODEL}" $LARGE_MODEL_ARGS
    sbatch --job-name "${MODEL}-dare_ties" slurm/sbatch/train.slurm      "${MODEL}" drop_grads_pct=0.2 gradient_aggregation_type=sign_agreement $LARGE_MODEL_ARGS
    sbatch --job-name "${MODEL}-ties"      slurm/sbatch/train.slurm      "${MODEL}" drop_grads_pct=0.2 gradient_aggregation_type=sign_agreement trim_mode=ties $LARGE_MODEL_ARGS
    sbatch --job-name "${MODEL}-coin"      slurm/sbatch/train_coin.slurm "${MODEL}" $LARGE_MODEL_ARGS
elif [ "$MODE" = "test" ]; then
    sbatch --job-name "${MODEL}-single"     slurm/sbatch/test.slurm "${MODEL}"
    sbatch --job-name "${MODEL}-single-all" slurm/sbatch/test.slurm "${MODEL}"
    sbatch --job-name "${MODEL}-mean"       slurm/sbatch/test.slurm "${MODEL}"
    sbatch --job-name "${MODEL}-dare_ties"  slurm/sbatch/test.slurm "${MODEL}"
    sbatch --job-name "${MODEL}-ties"       slurm/sbatch/test.slurm "${MODEL}"
    sbatch --job-name "${MODEL}-coin"       slurm/sbatch/test.slurm "${MODEL}"
elif [ "$MODE" = "compare" ]; then
    python src/eval/compare_runs.py "${MODEL}-single" "${MODEL}-mean" "${MODEL}-dare_ties" "${MODEL}-ties" "${MODEL}-coin" --model "${MODEL}" --override
else
    echo "Invalid mode: $MODE. Use 'train' or 'test'."
    exit 1
fi
