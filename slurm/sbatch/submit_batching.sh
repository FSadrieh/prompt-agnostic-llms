#!/bin/bash
set -e

# Usage check
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <split> <model_name>"
    echo "Example: $0 train Llama-1B"
    exit 1
fi

SPLIT=$1
MODEL_NAME=$2
CONFIG_FILE="cfgs/base_data_config.yaml"

get_yaml_value() {
    local key="$1"
    awk -F': *' -v key="$key" '$1 == key {print $2; exit}' "$CONFIG_FILE" | sed 's/#.*//' | xargs
}

DATASET_NAME=$(get_yaml_value "dataset_name")

if [ "$SPLIT" = "train" ]; then
    DATA_MODE=$(get_yaml_value "train_data_mode")
    BATCH_SIZE=$(get_yaml_value "train_batch_size")
elif [ "$SPLIT" = "validation" ]; then
    DATA_MODE="single_template_batches"
    BATCH_SIZE=$(get_yaml_value "batch_size_val")
else
    DATA_MODE="single_template_batches"
    BATCH_SIZE=$(get_yaml_value "batch_size_test")
fi

# Paths
TODO_FILE="unprepared_datasets/${DATASET_NAME}_${MODEL_NAME}_${SPLIT}_${DATA_MODE}_${BATCH_SIZE}_shards.txt"

echo "Checking for shard todo file: $TODO_FILE"

if [ ! -f "$TODO_FILE" ]; then
    echo "Error: $TODO_FILE does not exist."
    echo "Please run: python scripts/check_dataset_status.py --config $CONFIG_FILE model_name=${MODEL_NAME} splits='[${SPLIT}]'"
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
