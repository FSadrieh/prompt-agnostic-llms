#!/bin/bash
#SBATCH --job-name=TRL_%x
#SBATCH --output=slurm/output/trl_%x.txt
#SBATCH --error=slurm/error/trl_%x.txt
#SBATCH --partition=aisc-batch
#SBATCH --account=aisc
#SBATCH --qos=aisc
#SBATCH --exclude=ga03,gx17v1,gx15v1
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END
#SBATCH --mail-user=frederic.sadrieh@student.hpi.uni-potsdam.de

source ~/.bash_profile

conda activate tune

EXTRA_ARGS=("$@")

accelerate launch --num_processes 4 src/trl/train.py "${EXTRA_ARGS[@]}"

