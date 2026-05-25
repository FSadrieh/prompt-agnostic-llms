import argparse
import subprocess

SWEEP_LR = [1e-5, 3e-5, 5e-5, 7e-5, 9e-5, 1e-4]
SWEEP_JS = [0.1, 1.0, 10.0, 100.0]

MODEL_ARGS = {
    "Llama-1B": [1, {"train_micro_batch_size": 64}],
    "Qwen-1B": [1, {"train_micro_batch_size": 64}],
    "Llama-8B": [4, {"train_micro_batch_size": 16, "lora": True}],
    "Qwen-8B": [4, {"train_micro_batch_size": 16, "lora": True}],
}

METHOD_ARGS = {
    "coin": ["src/baselines/baseline_trainer.py", {"batch_mode": "coin", "template_mode": "majority"}],
    "ppcl": ["src/baselines/baseline_trainer.py", {"batch_mode": "ppcl", "template_mode": "majority", "compile": "false"}],
    "single_all_random": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_all_random"}],
    "single_all_random_majority": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_all_random", "template_mode": "majority"}],
    "single_all_templates_per_batch": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_all_templates_per_batch"}],
    "single_one": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_one"}],
    "single_one_template_per_batch": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_one_template_per_batch"}],
}

LR = {
    "Llama-1B_single": 5e-5,
    "Llama-1B_coin": 7e-5,
    "Llama-1B_ppcl": 3e-5,
    "Llama-8B_single": 5e-5,
    "Llama-8B_coin": 9e-5,
    "Llama-8B_ppcl": 1e-4,
    "Qwen-1B_single": 3e-5,
    "Qwen-1B_coin": 5e-5,
    "Qwen-1B_ppcl": 1e-5,
    "Qwen-8B_single": 1e-5,
    "Qwen-8B_coin": 5e-5,
    "Qwen-8B_ppcl": 1e-5,
}


def get_lr(model_name: str, batch_mode: str) -> float:
    if batch_mode in ["single_all_random", "single_all_templates_per_batch", "single_one", "single_one_template_per_batch"]:
        return LR[f"{model_name}_single"]

    return LR[f"{model_name}_{batch_mode}"]


def get_run_args(model_name: str, batch_mode: str) -> tuple[int, str, dict]:
    num_gpus, model_extra_args = MODEL_ARGS[model_name]
    trainer, mode_extra_args = METHOD_ARGS[batch_mode]
    lr = get_lr(model_name, batch_mode)
    extra_args = model_extra_args.copy()
    extra_args.update(mode_extra_args)
    extra_args["optimizer.lr"] = lr
    return num_gpus, trainer, extra_args


def build_prepare_command(model_name: str, batch_mode: str) -> str:
    _, mode_extra_args = METHOD_ARGS[batch_mode]
    relevant_args = {k: v for k, v in mode_extra_args.items() if k in ("batch_mode", "template_mode")}
    args_str = " ".join(f"{k}={v}" for k, v in relevant_args.items())
    return f"python prepare_data.py --config cfgs/base_data_config.yaml model_name={model_name} {args_str}"


def build_command(num_gpus: int, trainer_script: str, model_name: str, run_name: str, extra_args: dict) -> str:
    extra_args_str = " ".join([f"{key}={value}" for key, value in extra_args.items()])
    return f"tune run --nnodes 1 --nproc-per-node {num_gpus} {trainer_script} --config cfgs/base_config.yaml model_name={model_name} run_name={run_name} {extra_args_str}"  # noqa: E501

def build_prepare_launch_script(command: str) -> str:
    # TODO: Change here if you want to launch it differently for example pipe the command into an sbatch script
    return command

def build_launch_script(run_name: str, num_gpus: int, command: str) -> str:
    # TODO: Change here if you want to launch it differently for example pipe the command into an sbatch script
    return command

def launch_run(command: str) -> None:
    print(f"Launching command: {command}")
    subprocess.run(command, shell=True, check=True)

def sweep(model_name: str, batch_mode: str, should_sweep_js: bool = False):
    sweep_extra_args = {"run_test_after_training": 0, "max_steps_per_epoch": 2000, "run_val_every_n_steps": 500}
    num_gpus, trainer, extra_args = get_run_args(model_name, batch_mode)
    extra_args.update(sweep_extra_args)
    if should_sweep_js:
        return js_sweep(extra_args, num_gpus, trainer, model_name)
    base_run_name = f"sweep_{model_name}_{batch_mode}"
    commands = []
    for lr in SWEEP_LR:
        run_name = f"{base_run_name}_lr{lr}"
        extra_args["optimizer.lr"] = lr
        commands.append(build_command(num_gpus, trainer, model_name, run_name, extra_args))
    launch_run(build_launch_script(base_run_name, num_gpus, "\n".join(commands)))


def js_sweep(extra_args: dict, num_gpus: int, trainer: str, model_name: str, lr: float = 5e-5):
    commands = []
    base_run_name = f"sweep_{model_name}_ppcl_lr{lr}"
    extra_args["optimizer.lr"] = lr
    for js in SWEEP_JS:
        run_name = f"{base_run_name}_js{js}"
        extra_args["ppcl.js_loss_factor"] = js
        commands.append(build_command(num_gpus, trainer, model_name, run_name, extra_args))
    launch_run(build_launch_script(base_run_name, num_gpus, "\n".join(commands)))


def prepare(model_name: str, batch_mode: str) -> None:
    command = build_prepare_command(model_name, batch_mode)
    launch_run(build_prepare_launch_script(command))


def run(model_name: str, batch_mode: str):
    num_gpus, trainer, extra_args = get_run_args(model_name, batch_mode)
    run_name = f"{model_name}_{batch_mode}"
    command = build_command(num_gpus, trainer, model_name, run_name, extra_args)
    launch_run(build_launch_script(run_name, num_gpus, command))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch a sweep of experiments using sbatch.")
    parser.add_argument(
        "mode", choices=["prepare", "sweep", "run", "sweep_js"], help="Whether to run a sweep of experiments or a single run."
    )
    parser.add_argument("model_name", help="Name of the model to train.")
    parser.add_argument("batch_mode", help="Batch mode to use for training.")

    args = parser.parse_args()
    if args.mode == "sweep_js" and args.batch_mode != "ppcl":
        parser.error("The sweep_js mode is only compatible with the ppcl batch mode.")
    if args.mode == "prepare":
        prepare(args.model_name, args.batch_mode)
    elif "sweep" in args.mode:
        sweep(args.model_name, args.batch_mode, should_sweep_js=(args.mode == "sweep_js"))
    elif args.mode == "run":
        run(args.model_name, args.batch_mode)
