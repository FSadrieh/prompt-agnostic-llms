#!/bin/bash
set -e

# Usage check
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <split> <dataset_name> <model_name>"
    echo "Example: $0 test full Llama_1B"
    exit 1
fi

SPLIT=$1
DATASET_NAME=$2
MODEL_NAME=$3

# Paths
TODO_FILE="unprepared_datasets/${DATASET_NAME}_${MODEL_NAME}_${SPLIT}.txt"

echo "Checking for Todo file: $TODO_FILE"

if [ ! -f "$TODO_FILE" ]; then
    echo "Error: $TODO_FILE does not exist."
    echo "Please run: python scripts/check_dataset_status.py --config cfgs/data_config.yaml"
    exit 1
fi

# Calculate array size
N=$(wc -l < "$TODO_FILE")
if [ "$N" -eq 0 ]; then
    echo "Error: Todo file contains 0 lines."
    exit 1
fi

echo "Found $N tasks to process."

echo "Submitting job for SPLIT=$SPLIT, DATASET_NAME=$DATASET_NAME, MODEL_NAME=$MODEL_NAME"

# We export the variables so the SLURM script picks them up
sbatch \
    --array=0-$(($N - 1))%10 \
    --export=ALL,SPLIT=$SPLIT,DATASET_NAME=$DATASET_NAME,TODO_FILE=$TODO_FILE,MODEL_NAME=$MODEL_NAME \
    slurm/sbatch/tokenize.slurm
