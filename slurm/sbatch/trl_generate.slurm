#!/bin/bash
#SBATCH --job-name=generate_%x
#SBATCH --output=slurm/output/generate_%x.txt
#SBATCH --error=slurm/error/generate_%x.txt
#SBATCH --partition=aisc-batch
#SBATCH --account=aisc
#SBATCH --qos=aisc
#SBATCH --exclude=ga03,gx17v1,gx15v1
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END
#SBATCH --mail-user=frederic.sadrieh@student.hpi.uni-potsdam.de

# Usage:
# sbatch --job-name=<run_name> slurm/sbatch/test.slurm <model_name>
#
# Arguments:
#   <model_name>  - One of the models defined in models.py (e.g., Llama-1B, Llama-3B, Qwen-1B)
#   <run_name>    - Specified via --job-name, used for wandb run name and checkpoint saving
#
# Example:
#   sbatch --job-name=baseline_experiment slurm/sbatch/train.slurm Llama-1B

source ~/.bash_profile

conda activate tune

EXTRA_ARGS=("$@")

python src/trl/generate.py "${EXTRA_ARGS[@]}"
