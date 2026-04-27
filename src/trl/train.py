import argparse
import os

from datasets import load_from_disk
from print_on_steroids import logger
from transformers import AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer


def train_trl(model: str, mode: str):
    logger.info(f"Training with args: MODEL={model} MODE={mode}")

    dataset = load_from_disk(f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/train_trl_{mode}/")
    val_dataset = load_from_disk(f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/validation_trl_{mode}/")
    output_dir = f"/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts/trl/trl-{mode}-{model}"
    model_id = {
        "Qwen-1B": "Qwen/Qwen3-1.7B-Base",
        "Llama-1B": "meta-llama/Llama-3.2-1B",
    }[model]

    tokenizer_name = {
        "Qwen-1B": "Qwen/Qwen3-1.7B",
        "Llama-1B": "meta-llama/Llama-3.2-1B-Instruct",
    }[model]

    # Remove generation columns
    dataset = dataset.remove_columns(["templates"])
    val_dataset = val_dataset.remove_columns(["templates"])

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    training_args = SFTConfig(
        output_dir=output_dir,
        report_to="wandb",
        run_name=os.getenv("WANDB_RUN_NAME", f"trl-{mode}-{model}"),
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=10_000,
        save_strategy="steps",
        save_steps=10_000,
        per_device_train_batch_size=8,
        num_train_epochs=1,
        dataset_num_proc=32,
    )

    trainer = SFTTrainer(
        model=model_id,
        processing_class=tokenizer,
        train_dataset=dataset,
        eval_dataset=val_dataset,
        args=training_args,
    )
    trainer.evaluate()
    trainer.train()


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate TRL models.")
    parser.add_argument("mode", choices=["single", "all"])
    parser.add_argument("model", choices=["Qwen-1B", "Llama-1B"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(42)
    os.environ["HF_HOME"] = "/sc/projects/sci-aisc/prompt-agnostic-llms/.cache"
    train_trl(args.model, args.mode)
