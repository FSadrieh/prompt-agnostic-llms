#!/bin/bash
#SBATCH --job-name=Train_%x
#SBATCH --output=slurm/output/out_%x.txt
#SBATCH --error=slurm/error/err_%x.txt
#SBATCH --partition=aisc-batch
#SBATCH --account=aisc
#SBATCH --qos=aisc
#SBATCH --exclude=ga03
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END
#SBATCH --mail-user=frederic.sadrieh@student.hpi.uni-potsdam.de

# Use the job name as the model name. Please call the script with:
# sbatch --job-name=<model_name> slurm/sbatch/train.slurm
# with <model_name> being one of the models defined in models.py

MODEL_NAME=$SLURM_JOB_NAME
source ~/.bash_profile

conda activate tune

tune run --nnodes 1 --nproc-per-node 4 loss_approach.py --config cfgs/base_config.yaml model_name="${MODEL_NAME}"
