#!/bin/bash
set -e

MODE=${1:-parallel,normal}
# Parallel mode launches one job per dataset. Normal mode launches one for all datapreprocessing

TRAIN_DATASET_COUNT=$(python - <<'PY'
from src.data.dataset_definition import DATASETS
print(len(DATASETS["all"]["train"]))
PY
)

for model in Llama-1B Qwen-1B; do
    if [ "$MODE" = "parallel" ]; then
        for ((i=0; i<TRAIN_DATASET_COUNT; i++)); do
        # THIS ONLY MAKES SENSE IF YOU CAN SCHEDULE ALL OF THEM ON DIFFERENT NODES
        # I WOULD LAUNCH AN SBATCH HERE PER RUN (MUCH QUICKER THAN BATCHED)
            python prepare_data.py --config cfgs/base_data_config.yaml model_name="$model" idx="$i" splits=[train]
        done

    # needed to quickly pickup the results after paralleizing 
    python prepare_data.py --config cfgs/base_data_config.yaml model_name="$model"
    elif [ "$MODE" = "normal" ]; then
        python prepare_data.py --config cfgs/base_data_config.yaml model_name="$model"
    else
        echo "Invalid mode: $MODE. Use 'parallel' or 'normal'."
        exit 1
    fi

    # The commands for the validation and test scripts
    python prepare_data.py --config cfgs/base_data_config.yaml model_name="$model" splits=[validation,test] batch_mode=batched
done