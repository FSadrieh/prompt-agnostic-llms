#!/bin/sh
#PBS -N 0296_gated_attn
##PBS -v RTYPE=rt_HG  # Note: this is overridden by -v from submit_runs.sh
#PBS -l select=1
#PBS -l walltime=24:00:00
#PBS -P gcg51557
#PBS -S /bin/bash
#PBS -l select=1:ngpus=2
#PBS -q R9920261000

# cd ${PBS_O_WORKDIR}

if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
    module load cuda/12.6/12.6.1
fi

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

if [ -n "${PBS_O_WORKDIR:-}" ]; then
    PROJECT_ROOT="${PBS_O_WORKDIR}"
else
    PROJECT_ROOT=$(CDPATH= cd -- "${SCRIPT_DIR}/../.." && pwd)
fi

cd "${PROJECT_ROOT}"
VENV_ACTIVATE="${PROJECT_ROOT}/.venv/bin/activate"

if [ ! -f "${VENV_ACTIVATE}" ]; then
    printf '%s\n' "Error: expected local virtualenv at ${VENV_ACTIVATE}. Create it with 'uv venv' and 'uv sync' as described in README.md." >&2
    exit 1
fi

. "${VENV_ACTIVATE}"

case "${GROUP:?GROUP variable not set}" in
    1)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_all_random run_name=Llama-1B_single_all_random train_micro_batch_size=64 optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_all_templates_per_batch run_name=Llama-1B_single_all_templates_per_batch train_micro_batch_size=64 optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=2 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_one run_name=Llama-1B_single_one train_micro_batch_size=64 optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=3 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_one_template_per_batch run_name=Llama-1B_single_one_template_per_batch train_micro_batch_size=64 optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=4 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_all_random run_name=Qwen-1B_single_all_random train_micro_batch_size=64 optimizer.lr=3e-05 &
        CUDA_VISIBLE_DEVICES=5 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_all_templates_per_batch run_name=Qwen-1B_single_all_templates_per_batch train_micro_batch_size=64 optimizer.lr=3e-05 &
        CUDA_VISIBLE_DEVICES=6 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_one run_name=Qwen-1B_single_one train_micro_batch_size=64 optimizer.lr=3e-05 &
        CUDA_VISIBLE_DEVICES=7 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_one_template_per_batch run_name=Qwen-1B_single_one_template_per_batch train_micro_batch_size=64 optimizer.lr=3e-05 &
        ;;
    2)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=coin run_name=Llama-1B_coin train_micro_batch_size=64 train_template_mode=majority optimizer.lr=7e-05 &
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=coin run_name=Qwen-1B_coin train_micro_batch_size=64 train_template_mode=majority optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_one run_name=Qwen-8B_single_one train_micro_batch_size=32 lora=True optimizer.lr=1e-05 &
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_all_random run_name=Qwen-8B_single_all_random train_micro_batch_size=32 lora=True optimizer.lr=1e-05 &
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_all_templates_per_batch run_name=Qwen-8B_single_all_templates_per_batch train_micro_batch_size=32 lora=True optimizer.lr=1e-05 &
        ;;
    3)
        CUDA_VISIBLE_DEVICES=0,1 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_one_template_per_batch run_name=Qwen-8B_single_one_template_per_batch train_micro_batch_size=32 lora=True optimizer.lr=1e-05 &
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_all_random run_name=Llama-8B_single_all_random_majority train_micro_batch_size=32 lora=True optimizer.lr=1e-05 train_template_mode=majority &
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_all_random run_name=Llama-8B_single_all_random train_micro_batch_size=32 lora=True optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_all_templates_per_batch run_name=Llama-8B_single_all_templates_per_batch train_micro_batch_size=32 lora=True optimizer.lr=5e-05 &
        ;;
    4)
        CUDA_VISIBLE_DEVICES=0,1 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_one_template_per_batch run_name=Llama-8B_single_one_template_per_batch train_micro_batch_size=32 lora=True optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=Llama-8B_coin batch_mode=coin train_template_mode=majority train_micro_batch_size=32 lora=True optimizer.lr=9e-05 &
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=Qwen-8B_coin batch_mode=coin train_template_mode=majority train_micro_batch_size=32 lora=True optimizer.lr=5e-05 &
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_all_random run_name=Qwen-8B_single_all_random_majority train_micro_batch_size=32 lora=True optimizer.lr=1e-05 train_template_mode=majority &
        ;;
    5)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_all_random run_name=Llama-1B_single_all_random train_micro_batch_size=64 optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_all_templates_per_batch run_name=Llama-1B_single_all_templates_per_batch train_micro_batch_size=64 optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=2 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_one run_name=Llama-1B_single_one train_micro_batch_size=64 optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=3 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_one_template_per_batch run_name=Llama-1B_single_one_template_per_batch train_micro_batch_size=64 optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=4 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_all_random run_name=Qwen-1B_single_all_random train_micro_batch_size=64 optimizer.lr=3e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=5 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_all_templates_per_batch run_name=Qwen-1B_single_all_templates_per_batch train_micro_batch_size=64 optimizer.lr=3e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=6 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_one run_name=Qwen-1B_single_one train_micro_batch_size=64 optimizer.lr=3e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=7 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_one_template_per_batch run_name=Qwen-1B_single_one_template_per_batch train_micro_batch_size=64 optimizer.lr=3e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        ;;
    6)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=coin run_name=Llama-1B_coin train_micro_batch_size=64 train_template_mode=majority optimizer.lr=7e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=coin run_name=Qwen-1B_coin train_micro_batch_size=64 train_template_mode=majority optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_one run_name=Qwen-8B_single_one train_micro_batch_size=32 lora=True optimizer.lr=1e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_all_random run_name=Qwen-8B_single_all_random train_micro_batch_size=32 lora=True optimizer.lr=1e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_all_templates_per_batch run_name=Qwen-8B_single_all_templates_per_batch train_micro_batch_size=32 lora=True optimizer.lr=1e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        ;;
    7)
        CUDA_VISIBLE_DEVICES=0,1 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=sweep_Llama-8B_ppcl_lr3e-05 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=sweep_Llama-8B_ppcl_lr5e-05 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=sweep_Llama-8B_ppcl_lr7e-05 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=sweep_Llama-8B_ppcl_lr9e-05 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=9e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    8)
        CUDA_VISIBLE_DEVICES=0,1 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=sweep_Llama-8B_ppcl_lr0.0001 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=0.0001 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ppcl_lr3e-05 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ppcl_lr5e-05 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ppcl_lr7e-05 train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    9)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-1B batch_mode=single_all_random run_name=Llama-1B_single_all_random_majority train_micro_batch_size=64 optimizer.lr=5e-05 train_template_mode=majority &
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-1B batch_mode=single_all_random run_name=Qwen-1B_single_all_random_majority train_micro_batch_size=64 optimizer.lr=3e-05 train_template_mode=majority &
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=Qwen-8B_ppcl train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=1e-05 &
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=Llama-8B_ppcl train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=1e-04 &
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=Llama-8B_single_one train_micro_batch_size=32 lora=True batch_mode=single_one run_test=1 eval_batches=0 resume_from_checkpoint=0 &
        ;;
    10)
        CUDA_VISIBLE_DEVICES=0,1 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_all_random run_name=Llama-8B_single_all_random train_micro_batch_size=32 lora=True optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_one_template_per_batch run_name=Llama-8B_single_one_template_per_batch train_micro_batch_size=32 lora=True optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_all_templates_per_batch run_name=Llama-8B_single_all_templates_per_batch train_micro_batch_size=32 lora=True optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0 &
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=Llama-8B_coin batch_mode=coin train_template_mode=majority train_micro_batch_size=32 lora=True optimizer.lr=9e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        ;;
    11)
        CUDA_VISIBLE_DEVICES=0,1 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_all_random run_name=Qwen-8B_single_all_random_majority train_micro_batch_size=32 lora=True optimizer.lr=1e-05 train_template_mode=majority run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B batch_mode=single_all_random run_name=Llama-8B_single_all_random_majority train_micro_batch_size=32 lora=True optimizer.lr=1e-05 train_template_mode=majority  run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=4,5 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B batch_mode=single_one_template_per_batch run_name=Qwen-8B_single_one_template_per_batch train_micro_batch_size=32 lora=True optimizer.lr=1e-05  run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=6,7 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=Qwen-8B_coin batch_mode=coin train_template_mode=majority train_micro_batch_size=32 lora=True optimizer.lr=5e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0 &
        ;;
    12)
        CUDA_VISIBLE_DEVICES=0,1 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=Qwen-8B_ppcl train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=1e-05 run_test=1 eval_batches=0 resume_from_checkpoint=0&
        CUDA_VISIBLE_DEVICES=2,3 tune run --nnodes 1 --nproc-per-node 2 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml model_name=Llama-8B run_name=Llama-8B_ppcl train_micro_batch_size=32 lora=True batch_mode=ppcl train_template_mode=majority compile=false optimizer.lr=1e-04 run_test=1 eval_batches=0 resume_from_checkpoint=0 &
        ;;
    13)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_ties_lr1e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=1e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_ties_lr3e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=2 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_ties_lr5e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=3 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_ties_lr7e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_ties_lr9e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=9e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=5 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_ties_lr0.0001 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=0.0001 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=6 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_dare_ties_lr1e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=1e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=7 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_dare_ties_lr3e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    14)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_dare_ties_lr5e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_dare_ties_lr7e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=2 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_dare_ties_lr9e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=9e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=3 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Llama-1B run_name=sweep_Llama-1B_dare_ties_lr0.0001 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=0.0001 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_ties_lr1e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=1e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=5 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_ties_lr3e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=6 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_ties_lr5e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=7 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_ties_lr7e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    15)
        CUDA_VISIBLE_DEVICES=0 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_ties_lr9e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=9e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=1 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_ties_lr0.0001 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=0.0001 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=2 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_dare_ties_lr1e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=1e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=3 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_dare_ties_lr3e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_dare_ties_lr5e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=5 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_dare_ties_lr7e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=6 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_dare_ties_lr9e-05 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=9e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=7 tune run --nnodes 1 --nproc-per-node 1 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-1B run_name=sweep_Qwen-1B_dare_ties_lr0.0001 train_micro_batch_size=64 batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=0.0001 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    16)
        CUDA_VISIBLE_DEVICES=0,1,2,3 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ties_lr1e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=1e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5,6,7 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ties_lr3e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    17)
        CUDA_VISIBLE_DEVICES=0,1,2,3 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ties_lr5e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5,6,7 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ties_lr7e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    18)
        CUDA_VISIBLE_DEVICES=0,1,2,3 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ties_lr9e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=9e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5,6,7 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_ties_lr0.0001 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 trim_mode=ties optimizer.lr=0.0001 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    19)
        CUDA_VISIBLE_DEVICES=0,1,2,3 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_dare_ties_lr1e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=1e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5,6,7 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_dare_ties_lr3e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=3e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    20)
        CUDA_VISIBLE_DEVICES=0,1,2,3 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_dare_ties_lr5e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=5e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5,6,7 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_dare_ties_lr7e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=7e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    21)
        CUDA_VISIBLE_DEVICES=0,1,2,3 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_dare_ties_lr9e-05 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=9e-05 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        CUDA_VISIBLE_DEVICES=4,5,6,7 tune run --nnodes 1 --nproc-per-node 4 custom_full_finetune_distributed.py --config cfgs/base_config.yaml model_name=Qwen-8B run_name=sweep_Qwen-8B_dare_ties_lr0.0001 train_micro_batch_size=16 lora=True batch_mode=ppcl gradient_aggregation_type=sign_agreement drop_grads_pct=0.2 optimizer.lr=0.0001 run_test_after_training=0 max_steps_per_epoch=2000 run_val_every_n_steps=500&
        ;;
    *)
        printf '%s\n' "Error: unknown group '${GROUP}'" >&2
        exit 1
        ;;
esac

wait
