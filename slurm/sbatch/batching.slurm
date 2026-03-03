#!/bin/bash
#SBATCH --job-name=Batch_Preprocess_%x
#SBATCH --output=slurm/output/batch/%A_%a.out
#SBATCH --error=slurm/error/batch/%A_%a.err
#SBATCH --partition=cpu-batch
#SBATCH --account=sci-demelo
#SBATCH --exclude=ga03
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --mail-type=END

source ~/.bash_profile

conda activate tune

set -euo pipefail
export HF_HOME="/sc/projects/sci-aisc/prompt-agnostic-llms/.cache/hf_home"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"

mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE"

SHARD_ID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TODO_FILE")

echo "=================================================="
echo "TASK $SLURM_ARRAY_TASK_ID / JOB $SLURM_JOB_ID"
echo "Processing batch shard id: $SHARD_ID"
echo "=================================================="

python prepare_data.py \
    --config cfgs/base_data_config.yaml \
    model_name="${MODEL_NAME}" \
    splits="[${SPLIT}]" \
    batch_shard_id="${SHARD_ID}"
