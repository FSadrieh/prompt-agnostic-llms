#!/bin/bash
#SBATCH --job-name=Train_%x
#SBATCH --output=slurm/output/out_%x.txt
#SBATCH --error=slurm/error/err_%x.txt
#SBATCH --partition=aisc-batch
#SBATCH --account=aisc
#SBATCH --qos=aisc
#SBATCH --exclude=ga03,gx17v1,gx15v1,gx13v1
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END
#SBATCH --mail-user=frederic.sadrieh@student.hpi.uni-potsdam.de

# Usage:
# sbatch --job-name=<run_name> slurm/sbatch/train.slurm <model_name>
#
# Arguments:
#   <model_name>  - One of the models defined in models.py (e.g., Llama-1B, Llama-3B, Qwen-1B)
#   <run_name>    - Specified via --job-name, used for wandb run name and checkpoint saving
#   <extra_args>  - Additional arguments for the training script
#
# Example:
#   sbatch --job-name=baseline_experiment slurm/sbatch/train.slurm Llama-1B gradient_aggregation_type=single drop_grads_pct=0.5

MODEL_NAME=$1
# Forward all args after model name as config overrides.
shift
EXTRA_ARGS=("$@")
RUN_NAME=$SLURM_JOB_NAME

if [ -z "$MODEL_NAME" ]; then
    echo "Error: MODEL_NAME is required as first argument"
    echo "Usage: sbatch --job-name=<run_name> slurm/sbatch/train.slurm <model_name>"
    exit 1
fi

source ~/.bash_profile

conda activate tune

# Append sweep args to the extra args
SWEEP_ARGS="run_test_after_training=0 max_steps_per_epoch=2000"
EXTRA_ARGS+=($SWEEP_ARGS)

LR_TO_TEST="1e-5 3e-5 5e-5 7e-5 9e-5 1e-4"


for lr in $LR_TO_TEST; do
    LR_RUN_NAME="${RUN_NAME}_lr_${lr}"
    tune run --nnodes 1 --nproc-per-node "${SLURM_GPUS_ON_NODE:-4}" src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name="${MODEL_NAME}" run_name="${LR_RUN_NAME}" optimizer.lr="${lr}" "${EXTRA_ARGS[@]}"
done
