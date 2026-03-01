#!/bin/bash
set -e

# Usage check
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <split> <dataset_name> <model_name> <batch_size>"
    echo "Example: $0 train full Llama-1B 16"
    exit 1
fi

SPLIT=$1
DATASET_NAME=$2
MODEL_NAME=$3
BATCH_SIZE=$4

# Paths
TODO_FILE="unprepared_datasets/${DATASET_NAME}_${MODEL_NAME}_${SPLIT}_${BATCH_SIZE}_shards.txt"

echo "Checking for shard todo file: $TODO_FILE"

if [ ! -f "$TODO_FILE" ]; then
    echo "Error: $TODO_FILE does not exist."
    echo "Please run: python scripts/check_dataset_status.py --config cfgs/base_data_config.yaml model_name=${MODEL_NAME} splits='[${SPLIT}]'"
    exit 1
fi

# Calculate array size
N=$(wc -l < "$TODO_FILE")
if [ "$N" -eq 0 ]; then
    echo "Error: Todo file contains 0 lines."
    exit 1
fi

echo "Found $N batch shards to process."
echo "Submitting batching array for SPLIT=$SPLIT, DATASET_NAME=$DATASET_NAME, MODEL_NAME=$MODEL_NAME"

sbatch \
    --array=0-$(($N - 1))%32 \
    --export=ALL,SPLIT=$SPLIT,TODO_FILE=$TODO_FILE,MODEL_NAME=$MODEL_NAME \
    slurm/sbatch/batching.slurm
