import argparse
import subprocess

SWEEP_LR = [1e-5, 3e-5, 5e-5, 7e-5, 9e-5, 1e-4]
SWEEP_JS = [1.0, 10.0, 100.0]

MODEL_ARGS = {
    "Llama-1B": [1, {"train_micro_batch_size": 64}],
    "Qwen-1B": [1, {"train_micro_batch_size": 64}],
    "Llama-8B": [4, {"train_micro_batch_size": 16, "lora": True}],
    "Qwen-8B": [4, {"train_micro_batch_size": 16, "lora": True}],
}

METHOD_ARGS = {
    "coin": ["src/baselines/baseline_trainer.py", {"batch_mode": "coin", "template_mode": "majority"}],
    "ppcl": ["src/baselines/baseline_trainer.py", {"batch_mode": "ppcl", "template_mode": "majority", "compile": "false"}],
    "all_shuffled": ["src/baselines/baseline_trainer.py", {"batch_mode": "all_shuffled"}],
    "all_in_one_batch": ["src/baselines/baseline_trainer.py", {"batch_mode": "all_in_one_batch"}],
    "single_0": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_0"}],
    "single_1": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_0"}],
    "single_2": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_2"}],
    "one_at_a_time": ["src/baselines/baseline_trainer.py", {"batch_mode": "one_at_a_time"}],
    "ties": [
        "custom_full_finetune_distributed.py",
        {"batch_mode": "ppcl", "gradient_aggregation_type": "sign_agreement", "drop_grads_pct": 0.2, "trim_mode": "ties"},
    ],
    "dare_ties": [
        "custom_full_finetune_distributed.py",
        {"batch_mode": "ppcl", "gradient_aggregation_type": "sign_agreement", "drop_grads_pct": 0.2},
    ],
}

LR = {
    "Llama-1B_single": 5e-5,
    "Llama-1B_coin": 7e-5,
    "Llama-1B_ppcl": 3e-5,
    "Llama-1B_ties": 5,  # TBD:
    "Llama-1B_dare_ties": 5,  # TBD:
    "Llama-8B_single": 5e-5,
    "Llama-8B_coin": 9e-5,
    "Llama-8B_ppcl": 1e-4,
    "Llama-8B_ties": 5,  # TBD:
    "Llama-8B_dare_ties": 5,  # TBD:
    "Qwen-1B_single": 3e-5,
    "Qwen-1B_coin": 5e-5,
    "Qwen-1B_ppcl": 1e-5,
    "Qwen-1B_ties": 5,  # TBD:
    "Qwen-1B_dare_ties": 5,  # TBD:
    "Qwen-8B_single": 1e-5,
    "Qwen-8B_coin": 5e-5,
    "Qwen-8B_ppcl": 1e-5,
    "Qwen-8B_ties": 5,  # TBD:
    "Qwen-8B_dare_ties": 5,  # TBD:
}


def get_lr(model_name: str, batch_mode: str) -> float:
    if batch_mode.startswith("single") or batch_mode in ["all_shuffled", "all_in_one_batch", "one_at_a_time"]:
        return LR[f"{model_name}_single"]

    return LR[f"{model_name}_{batch_mode}"]


def get_run_args(model_name: str, batch_mode: str, is_test: bool) -> tuple[int, str, dict]:
    num_gpus, model_extra_args = MODEL_ARGS[model_name]
    trainer, mode_extra_args = METHOD_ARGS[batch_mode]
    lr = get_lr(model_name, batch_mode)
    extra_args = model_extra_args.copy()
    extra_args.update(mode_extra_args)
    extra_args["optimizer.lr"] = lr
    if is_test:
        extra_args.update({"run_test": True, "eval_batches": 0, "resume_from_checkpoint": False})
    return num_gpus, trainer, extra_args


def build_command(num_gpus: int, trainer_script: str, model_name: str, run_name: str, extra_args: dict) -> str:
    extra_args_str = " ".join([f"{key}={value}" for key, value in extra_args.items()])
    return f"tune run --nnodes 1 --nproc-per-node {num_gpus} {trainer_script} --config cfgs/base_config.yaml model_name={model_name} run_name={run_name} {extra_args_str}"  # noqa: E501


def build_sbatch(run_name: str, num_gpus: int, command: str) -> str:
    return f'sbatch --job-name={run_name} --gpus={num_gpus} slurm/sbatch/train.slurm "{command}"'


def launch_run(command: str) -> None:
    print(f"Launching command: {command}")
    subprocess.run(command, shell=True, check=True)


def sweep(model_name: str, batch_mode: str):
    sweep_extra_args = {"run_test_after_training": 0, "max_steps_per_epoch": 2000, "run_val_every_n_steps": 500}
    num_gpus, trainer, extra_args = get_run_args(model_name, batch_mode, False)
    extra_args.update(sweep_extra_args)
    # if batch_mode == "ppcl":
    #     return js_sweep(extra_args, num_gpus, trainer, model_name)
    base_run_name = f"sweep_{model_name}_{batch_mode}"
    commands = []
    for lr in SWEEP_LR:
        run_name = f"{base_run_name}_lr{lr}"
        extra_args["optimizer.lr"] = lr
        commands.append(build_command(num_gpus, trainer, model_name, run_name, extra_args))
    launch_run(build_sbatch(base_run_name, num_gpus, "\n".join(commands)))


def js_sweep(extra_args: dict, num_gpus: int, trainer: str, model_name: str, lr: float = 5e-5):
    commands = []
    base_run_name = f"sweep_{model_name}_ppcl_lr{lr}"
    extra_args["optimizer.lr"] = lr
    for js in SWEEP_JS:
        run_name = f"{base_run_name}_js{js}"
        extra_args["ppcl.js_loss_factor"] = js
        commands.append(build_command(num_gpus, trainer, model_name, run_name, extra_args))
    launch_run(build_sbatch(base_run_name, num_gpus, "\n".join(commands)))


def run(model_name: str, batch_mode: str, is_test: bool):
    num_gpus, trainer, extra_args = get_run_args(model_name, batch_mode, is_test)
    run_name = f"{model_name}_{batch_mode}"
    command = build_command(num_gpus, trainer, model_name, run_name, extra_args)
    launch_run(build_sbatch(run_name, num_gpus, command))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch a sweep of experiments using sbatch.")
    parser.add_argument("mode", choices=["sweep", "run", "test"], help="Whether to run a sweep of experiments or a single run.")
    parser.add_argument("model_name", help="Name of the model to train.")
    parser.add_argument("batch_mode", help="Batch mode to use for training.")

    args = parser.parse_args()
    if args.mode == "sweep":
        sweep(args.model_name, args.batch_mode)
    else:
        if args.batch_mode == "all":
            for mode in METHOD_ARGS:
                run(args.model_name, mode, args.mode == "test")
        else:
            run(args.model_name, args.batch_mode, args.mode == "test")
