#!/bin/bash
#SBATCH --job-name=Test_%x
#SBATCH --output=slurm/output/test_%x.txt
#SBATCH --error=slurm/error/test_%x.txt
#SBATCH --partition=aisc-batch
#SBATCH --account=aisc
#SBATCH --qos=aisc
#SBATCH --exclude=ga03,gx17v1,gx15v1
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END
#SBATCH --mail-user=frederic.sadrieh@student.hpi.uni-potsdam.de

# Usage:
# sbatch --job-name=<run_name> slurm/sbatch/test.slurm <model_name>
#
# Arguments:
#   <model_name>  - One of the models defined in models.py (e.g., Llama-1B, Llama-8B, Qwen-1B, Qwen-8B)
#   <run_name>    - Specified via --job-name, used for wandb run name and checkpoint saving
#
# Example:
#   sbatch --job-name=baseline_experiment slurm/sbatch/train.slurm Llama-1B

MODEL_NAME=$1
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

tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name="${MODEL_NAME}" run_name="${RUN_NAME}" run_test=1 eval_batches=0 "${EXTRA_ARGS[@]}"
