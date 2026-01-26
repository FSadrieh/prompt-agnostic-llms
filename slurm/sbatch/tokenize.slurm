#!/bin/bash
#SBATCH --job-name=Batch_Tokenize_%x
#SBATCH --output=slurm/output/tok/%A_%a.out
#SBATCH --error=slurm/error/tok/%A_%a.err
#SBATCH --partition=cpu-batch
#SBATCH --account=sci-demelo
#SBATCH --exclude=ga03
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=24:00:00               # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END

source ~/.bash_profile

conda activate tune

set -euo pipefail
export HF_HOME="/sc/projects/sci-aisc/prompt-agnostic-llms/.cache/hf_home"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"

mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE"

SPEC=$(sed -n "$(($SLURM_ARRAY_TASK_ID + 1))p" "$TODO_FILE")

echo "=================================================="
echo "TASK $SLURM_ARRAY_TASK_ID / JOB $SLURM_JOB_ID"
echo "Processing dataset spec: $SPEC"
echo "=================================================="

python prepare_data.py --config cfgs/base_data_config.yaml only_tokenize_data=True tokenize_dataset="${SPEC}" splits="[${SPLIT}]" model_name="${MODEL_NAME}"
