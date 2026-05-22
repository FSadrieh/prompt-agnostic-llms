#!/bin/bash
#SBATCH --job-name=296_gated_attn
#SBATCH --array=1-10
#SBATCH --time=24:00:00
#SBATCH --cpus-per-gpu=2
#SBATCH --mem-per-cpu=64G
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=2

set -euo pipefail

# Usage:
#   sbatch scripts/benchmark/launch_runs_array.sbatch
#   DRY_RUN=1 SLURM_ARRAY_TASK_ID=1 bash scripts/benchmark/launch_runs_array.sbatch
#
# Runs exactly one benchmark command per Slurm array task using two GPUs.
# CUDA_VISIBLE_DEVICES is intentionally omitted so Slurm manages GPU visibility.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_ACTIVATE="${PROJECT_ROOT}/.venv/bin/activate"

if [[ ! -f "${VENV_ACTIVATE}" ]]; then
    echo "Error: expected local virtualenv at ${VENV_ACTIVATE}. Create it with 'uv venv' and 'uv sync'." >&2
    exit 1
fi

cd "${PROJECT_ROOT}"
source "${VENV_ACTIVATE}"

COMMANDS=(
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_all_random run_name=Llama-1B_single_all_random train_micro_batch_size=64 optimizer.lr=5e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_all_templates_per_batch run_name=Llama-1B_single_all_templates_per_batch train_micro_batch_size=64 optimizer.lr=5e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_one run_name=Llama-1B_single_one train_micro_batch_size=64 optimizer.lr=5e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_one_template_per_batch run_name=Llama-1B_single_one_template_per_batch train_micro_batch_size=64 optimizer.lr=5e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_all_random run_name=Qwen-1B_single_all_random train_micro_batch_size=64 optimizer.lr=3e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_all_templates_per_batch run_name=Qwen-1B_single_all_templates_per_batch train_micro_batch_size=64 optimizer.lr=3e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_one run_name=Qwen-1B_single_one train_micro_batch_size=64 optimizer.lr=3e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_one_template_per_batch run_name=Qwen-1B_single_one_template_per_batch train_micro_batch_size=64 optimizer.lr=3e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=coin run_name=Llama-1B_coin train_micro_batch_size=64 template_mode=majority optimizer.lr=7e-05'
    'tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=coin run_name=Qwen-1B_coin train_micro_batch_size=64 template_mode=majority optimizer.lr=5e-05'
)

TOTAL_RUNS=${#COMMANDS[@]}
TASK_ID=${SLURM_ARRAY_TASK_ID:-}

if [[ -z "${TASK_ID}" ]]; then
    echo "Error: SLURM_ARRAY_TASK_ID is not set." >&2
    exit 1
fi

if ! [[ "${TASK_ID}" =~ ^[0-9]+$ ]]; then
    echo "Error: SLURM_ARRAY_TASK_ID must be an integer, got '${TASK_ID}'." >&2
    exit 1
fi

if (( TASK_ID < 1 || TASK_ID > TOTAL_RUNS )); then
    echo "Error: SLURM_ARRAY_TASK_ID=${TASK_ID} is out of range. Expected 1-${TOTAL_RUNS}." >&2
    exit 1
fi

COMMAND_INDEX=$((TASK_ID - 1))
COMMAND=${COMMANDS[COMMAND_INDEX]}

echo
echo "[${TASK_ID}/${TOTAL_RUNS}] ${COMMAND}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "Dry run completed."
else
    eval "${COMMAND}"
    echo "Run completed."
fi



