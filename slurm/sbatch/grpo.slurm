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
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END
#SBATCH --mail-user=frederic.sadrieh@student.hpi.uni-potsdam.de

# Usage:
# sbatch --job-name=<run_name> slurm/sbatch/train.slurm <model_name>
#
# Arguments:
#   <model_name>  - One of the models defined in models.py (e.g., Llama-1B, Llama-8B, Qwen-1B, Qwen-8B)
#   <run_name>    - Specified via --job-name, used for wandb run name and checkpoint saving
#   <batch_mode>  - Which data setup to run
#

RUN_NAME=$SLURM_JOB_NAME
MODEL_NAME=$1
BATCHMODE=$2


source ~/.bash_profile

conda activate tune

echo "Running command: $TUNE_COMMAND"

python grpo.py --config cfgs/base_grpo_config.yaml model_name="{$MODEL_NAME}" batch_mode="{$BATCHMODE}" run_name="{$RUN_NAME}"
