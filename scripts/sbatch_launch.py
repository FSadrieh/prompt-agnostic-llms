import argparse
import subprocess

SWEEP_LR = [1e-5, 3e-5, 5e-5, 7e-5, 9e-5, 1e-4]
SWEEP_JS = [0.1, 1.0, 10.0, 100.0]
TEST_TIME_LIMIT = "03:00:00"

MODEL_ARGS = {
    "Llama-1B": [1, {"train_micro_batch_size": 64}],
    "Qwen-1B": [1, {"train_micro_batch_size": 64}],
    "Llama-8B": [4, {"train_micro_batch_size": 16, "lora": True}],
    "Qwen-8B": [4, {"train_micro_batch_size": 16, "lora": True}],
}

METHOD_ARGS = {
    "coin": ["src/baselines/baseline_trainer.py", {"batch_mode": "coin", "train_template_mode": "majority"}],
    "coin_gen": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "coin", "train_template_mode": "majority", "coin.pool_mode": "gen"},
    ],
    "ppcl": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "ppcl", "train_template_mode": "majority", "compile": "false"},
    ],
    "all_shuffled": ["src/baselines/baseline_trainer.py", {"batch_mode": "all_shuffled"}],
    "all_in_one_batch": ["src/baselines/baseline_trainer.py", {"batch_mode": "all_in_one_batch"}],
    "single_0": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_0"}],
    "single_1": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_1"}],
    "single_2": ["src/baselines/baseline_trainer.py", {"batch_mode": "single_2"}],
    "single_random": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "single_random"},
    ],
    # One template per dataset read from selected_templates/<model>_{worst,best}.json (path injected in get_run_args).
    "single_worst": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "single_specific", "train_template_mode": "all"},
    ],
    "single_best": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "single_specific", "train_template_mode": "all"},
    ],
    # Template-count sweep: single_random (1) -> 2 -> 3 -> all majority (all_shuffled) -> non-majority.
    # all_shuffled* keeps the first n templates per example; prepare the matching data first (same template_mode).
    "all_shuffled_2_templates": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "all_shuffled_2_templates"},
    ],
    "all_shuffled_3_templates": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "all_shuffled_3_templates"},
    ],
    "all_shuffled_non_majority": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "all_shuffled", "train_template_mode": "all"},
    ],
    "one_at_a_time": ["src/baselines/baseline_trainer.py", {"batch_mode": "one_at_a_time"}],
    "ties": [
        "custom_full_finetune_distributed.py",
        {"batch_mode": "ppcl", "gradient_aggregation_type": "sign_agreement", "drop_grads_pct": 0.2, "trim_mode": "ties"},
    ],
    "dare_ties": [
        "custom_full_finetune_distributed.py",
        {"batch_mode": "ppcl", "gradient_aggregation_type": "sign_agreement", "drop_grads_pct": 0.2},
    ],
    # EMNLP 2026 setup: the data-construction methods trained on all templates instead of the majority templates.
    # (EMNLP "All shuffled" is all_shuffled_non_majority above; PPCL and CoIN always use the majority templates.)
    "all_in_one_batch_all": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "all_in_one_batch", "train_template_mode": "all"},
    ],
    "one_at_a_time_all": [
        "src/baselines/baseline_trainer.py",
        {"batch_mode": "one_at_a_time", "train_template_mode": "all"},
    ],
}

LR = {
    "Llama-1B_single": 5e-5,
    "Llama-1B_coin": 7e-5,
    "Llama-1B_ppcl": 3e-5,
    "Llama-1B_ties": 5e-5,
    "Llama-1B_dare_ties": 5e-5,
    "Llama-8B_single": 5e-5,
    "Llama-8B_coin": 9e-5,
    "Llama-8B_ppcl": 1e-4,
    "Llama-8B_ties": 9e-5,
    "Llama-8B_dare_ties": 9e-5,
    "Qwen-1B_single": 3e-5,
    "Qwen-1B_coin": 5e-5,
    "Qwen-1B_ppcl": 1e-5,
    "Qwen-1B_ties": 3e-5,
    "Qwen-1B_dare_ties": 3e-5,
    "Qwen-8B_single": 1e-5,
    "Qwen-8B_coin": 5e-5,
    "Qwen-8B_ppcl": 1e-5,
    "Qwen-8B_ties": 1e-5,
    "Qwen-8B_dare_ties": 1e-5,
}


def get_lr(model_name: str, batch_mode: str) -> float:
    batch_mode = batch_mode.removesuffix("_all")  # EMNLP all-template variants share the learning rates
    if batch_mode.startswith(("single", "all_shuffled")) or batch_mode in ["all_in_one_batch", "one_at_a_time"]:
        return LR[f"{model_name}_single"]
    if batch_mode.startswith("coin"):
        return LR[f"{model_name}_coin"]
    if batch_mode.startswith("dare_ties"):
        return LR[f"{model_name}_dare_ties"]
    if batch_mode.startswith("ties"):
        return LR[f"{model_name}_ties"]

    return LR[f"{model_name}_{batch_mode}"]


def get_run_args(model_name: str, batch_mode: str) -> tuple[int, str, dict]:
    num_gpus, model_extra_args = MODEL_ARGS[model_name]
    trainer, mode_extra_args = METHOD_ARGS[batch_mode]
    lr = get_lr(model_name, batch_mode)
    extra_args = model_extra_args.copy()
    extra_args.update(mode_extra_args)
    extra_args["optimizer.lr"] = lr
    if batch_mode in ("single_worst", "single_best"):
        selection = batch_mode.split("_")[1]  # "worst" or "best"
        extra_args["single_template_map"] = f"selected_templates/{model_name}_{selection}.json"
    if (batch_mode.startswith("ties") or batch_mode.startswith("dare_ties")) and num_gpus == 1:
        num_gpus = 2
        extra_args["train_micro_batch_size"] = extra_args["train_micro_batch_size"] // 2
    return num_gpus, trainer, extra_args


def build_command(num_gpus: int, trainer_script: str, model_name: str, run_name: str, extra_args: dict) -> str:
    extra_args_str = " ".join([f"{key}={value}" for key, value in extra_args.items()])
    return f"tune run --nnodes 1 --nproc-per-node {num_gpus} {trainer_script} --config cfgs/base_config.yaml model_name={model_name} run_name={run_name} {extra_args_str}"  # noqa: E501


def build_sbatch(job_name: str, num_gpus: int, command: str, time_limit: str | None = None) -> str:
    time_arg = f" --time={time_limit}" if time_limit else ""
    return f'sbatch --job-name={job_name} --gpus={num_gpus}{time_arg} slurm/sbatch/train.slurm "{command}"'


def launch_run(command: str) -> None:
    print(f"Launching command: {command}")
    subprocess.run(command, shell=True, check=True)


def sweep(model_name: str, batch_mode: str, sweep_js: bool = False):
    sweep_extra_args = {"run_test_after_training": 0, "max_steps_per_epoch": 2000, "run_val_every_n_steps": 500}
    num_gpus, trainer, extra_args = get_run_args(model_name, batch_mode)
    extra_args.update(sweep_extra_args)
    if batch_mode == "ppcl" and sweep_js:
        return js_sweep(extra_args, num_gpus, trainer, model_name)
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


def get_prepare_args(method: str) -> tuple[str, str]:
    """Data-prep (batch_mode, template_mode) that a training method needs.

    single_* training modes read the plain 'batched' data; every other mode reads data prepared
    under its own batch_mode. coin/ppcl are always majority. Validation/test data (always 'batched')
    is produced by every prepare call, so it comes along for free.
    """
    _, mode_extra_args = METHOD_ARGS[method]
    train_batch_mode = mode_extra_args.get("batch_mode", "batched")
    data_batch_mode = "batched" if train_batch_mode.startswith("single_") else train_batch_mode
    template_mode = mode_extra_args.get("train_template_mode", "majority")
    if data_batch_mode in ("coin", "ppcl"):
        template_mode = "majority"
    return data_batch_mode, template_mode


def build_prepare_sbatch(model_name: str, batch_mode: str, template_mode: str) -> str:
    job_name = f"Prep_{model_name}_{batch_mode}_{template_mode}"
    # model_name is passed as a CLI arg so it overrides the model name the slurm script derives from
    # the job name (CLI key=value wins over the config / job-name default).
    args = f"model_name={model_name} batch_mode={batch_mode} template_mode={template_mode}"
    return f"sbatch --job-name={job_name} slurm/sbatch/preprocessdata.slurm {args}"


def prepare(model_name: str, batch_mode: str) -> None:
    methods = list(METHOD_ARGS) if batch_mode == "all" else [batch_mode]
    launched: set[tuple[str, str]] = set()
    for method in methods:
        data_config = get_prepare_args(method)
        if data_config in launched:  # several methods share the same prepared data
            continue
        launched.add(data_config)
        launch_run(build_prepare_sbatch(model_name, *data_config))


def run(model_name: str, batch_mode: str, mode: str):
    num_gpus, trainer, extra_args = get_run_args(model_name, batch_mode)
    run_name = f"{model_name}_{batch_mode}"

    if mode.startswith("test"):
        job_name = f"{run_name}_test"
        time_limit = TEST_TIME_LIMIT
        extra_args.update({"run_test": True, "eval_batches": 0, "resume_from_checkpoint": False})
        if mode == "test_maj":
            extra_args.update({"eval_template_mode": "majority", "calculate_js_div_and_hidden_sim": True})
            job_name = f"{job_name}_maj"
        else:
            # Training already auto-tested on the config default (majority); this separate test
            # covers all templates (-> test_prediction_data.json, the main robustness evaluation).
            extra_args.update({"eval_template_mode": "all"})
    else:
        job_name = run_name
        time_limit = None

    command = build_command(num_gpus, trainer, model_name, run_name, extra_args)
    launch_run(build_sbatch(job_name, num_gpus, command, time_limit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch a sweep of experiments using sbatch.")
    parser.add_argument(
        "mode",
        choices=["prepare", "sweep", "sweep_js", "run", "test", "test_maj"],
        help="prepare data, sweep hyperparameters, run training, or test a trained run.",
    )
    parser.add_argument("model_name", help="Name of the model to train.")
    parser.add_argument("batch_mode", help="Method to use (a key of METHOD_ARGS), or 'all' for every method.")

    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.model_name, args.batch_mode)
    elif args.mode.startswith("sweep"):
        sweep(args.model_name, args.batch_mode, args.mode == "sweep_js")
    else:
        if args.batch_mode == "all":
            for mode in METHOD_ARGS:
                run(args.model_name, mode, args.mode)
        else:
            run(args.model_name, args.batch_mode, args.mode)
