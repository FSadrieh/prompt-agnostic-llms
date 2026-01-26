#!/bin/bash
#SBATCH --job-name=Preprocess_%x
#SBATCH --output=slurm/output/preprocess_%x.txt
#SBATCH --error=slurm/error/preprocess_%x.txt
#SBATCH --partition=cpu-batch
#SBATCH --account=sci-demelo
#SBATCH --exclude=ga03
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=24:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END
#SBATCH --mail-user=frederic.sadrieh@student.hpi.uni-potsdam.de

MODEL_NAME=$SLURM_JOB_NAME

source ~/.bash_profile

conda activate tune

python prepare_data.py --config cfgs/base_data_config.yaml model_name="${MODEL_NAME}"