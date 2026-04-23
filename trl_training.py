import argparse
import json
import os
from glob import glob

import torch
from datasets import load_from_disk
from print_on_steroids import logger
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, pipeline, set_seed
from trl import SFTConfig, SFTTrainer

from src.utils import wait_for_debugger

# ARGS
MODE_DEFAULT = "single"  # "single" or "all"
MODEL_DEFAULT = "Qwen-1B"  # "Qwen-1B", "Llama-1B", or "Gemma-31B"
TRAIN_DEFAULT = False  # Whether to train the model or just evaluate it
BATCH_SIZE_DEFAULT = 1  # 64  # Batch size used for generation during evaluation
TARGET_NEW_TOKENS_PER_BATCH_DEFAULT = 32768  # Adaptive budget for (batch_size * max_new_tokens)

MODEL_CONFIGS = {
    "Qwen-1B": {
        "train_model_id": "Qwen/Qwen3-1.7B-Base",
        "assistant_start": "assistant\n<think>\n\n</think>\n\n",
        "eot_token": "<|im_end|>",
        "eval_source": "checkpoint",
        "generation_kwargs": {
            "temperature": 0.6,
            "top_k": 300,
            "do_sample": True,
        },
    },
    "Llama-1B": {
        "train_model_id": "meta-llama/Llama-3.2-1B",
        "assistant_start": "assistant\n\n",
        "eot_token": "TODO:",
        "eval_source": "checkpoint",
        "generation_kwargs": {
            "temperature": 0.6,
            "top_k": 300,
            "do_sample": True,
        },
    },
    "Gemma-31B": {
        "train_model_id": None,
        "hub_model_id": "google/gemma-4-31B",
        "assistant_start": "assistant\n",
        "eot_token": "<end_of_turn>",
        "eval_source": "hub",
        "generation_kwargs": {
            "temperature": 1.0,
            "top_k": 64,
            "top_p": 0.95,
            "do_sample": True,
        },
    },
}

wait_for_debugger(True)
set_seed(42)


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate TRL models.")
    parser.add_argument("--mode", choices=["single", "all"], default=MODE_DEFAULT)
    parser.add_argument("--model", choices=["Qwen-1B", "Llama-1B", "Gemma-31B"], default=MODEL_DEFAULT)
    parser.add_argument("--train", action="store_true", default=TRAIN_DEFAULT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT)
    parser.add_argument("--target-new-tokens-per-batch", type=int, default=TARGET_NEW_TOKENS_PER_BATCH_DEFAULT)
    return parser.parse_args()


args = parse_args()
MODE = args.mode
MODEL = args.model
TRAIN = args.train
BATCH_SIZE = args.batch_size
TARGET_NEW_TOKENS_PER_BATCH = args.target_new_tokens_per_batch

if MODEL not in MODEL_CONFIGS:
    raise ValueError(f"Unsupported MODEL '{MODEL}'. Supported: {list(MODEL_CONFIGS.keys())}")

model_cfg = MODEL_CONFIGS[MODEL]

val_dataset = load_from_disk(f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/validation_trl_{MODE}/")
output_dir = f"/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts/trl-{MODE}-{MODEL}"


def train_trl():
    if model_cfg["train_model_id"] is None:
        raise ValueError(f"Training is not configured for MODEL='{MODEL}'. Use TRAIN=False for generation.")

    logger.info(f"Training with args: MODEL={MODEL} MODE={MODE} output_dir={output_dir}")

    dataset = load_from_disk(f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/train_trl_{MODE}/")
    training_args = SFTConfig(
        output_dir=output_dir,
        report_to="wandb",
        run_name=os.getenv("WANDB_RUN_NAME", f"trl-{MODE}-{MODEL}"),
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        per_device_train_batch_size=8,
        num_train_epochs=1,
    )

    trainer = SFTTrainer(
        model=model_cfg["train_model_id"],
        train_dataset=dataset,
        eval_dataset=val_dataset,
        args=training_args,
    )
    trainer.evaluate()
    trainer.train()


# HELPERS
def sort_samples_by_label_length(tokenizer) -> list[dict]:
    logger.info("Computing label lengths for ordered/adaptive batching.")
    sample_infos = [
        {"index": i, "label_length": len(tokenizer(sample["completion"]["content"])["input_ids"])}
        for i, sample in tqdm(enumerate(val_dataset), desc="Computing label lengths")
    ]

    # Process shortest-to-longest so batch size naturally shrinks as generations get longer.
    sample_infos.sort(key=lambda x: x["label_length"])
    return sample_infos


def get_batch_size(sample_infos: list[dict], cursor: int, assistant_start_len: int) -> int:
    current_label_len = sample_infos[cursor]["label_length"]
    current_max_new_tokens = current_label_len + assistant_start_len
    dynamic_batch_size = max(
        1,
        min(
            BATCH_SIZE,
            TARGET_NEW_TOKENS_PER_BATCH // max(1, current_max_new_tokens),
        ),
    )
    return dynamic_batch_size


def get_batch(dynamic_batch_size: int, sample_infos: list[dict], cursor: int, assistant_start_len: int):
    batch_end = min(cursor + dynamic_batch_size, len(sample_infos))
    batch_infos = sample_infos[cursor:batch_end]
    batch_samples = [val_dataset[entry["index"]] for entry in batch_infos]
    prompts = [normalize_prompt(sample["prompt"]) for sample in batch_samples]
    labels = [sample["completion"]["content"] for sample in batch_samples]

    max_new_tokens = max(entry["label_length"] for entry in batch_infos) + assistant_start_len
    return prompts, labels, max_new_tokens, batch_samples


def normalize_prompt(prompt):
    if isinstance(prompt, dict):
        return [prompt]
    return prompt


def evaluate():
    logger.info(
        f"ARGS: MODEL={MODEL} MODE={MODE} TRAIN={TRAIN} BATCH_SIZE={BATCH_SIZE} "
        f"TARGET_NEW_TOKENS_PER_BATCH={TARGET_NEW_TOKENS_PER_BATCH} output_dir={output_dir}"
    )
    if os.path.exists(f"{output_dir}/generation_results.json"):
        raise ValueError(
            f"Generation results already exist at {output_dir}/generation_results.json."
            "Please remove them before running evaluation again to avoid overwriting."
        )

    assistant_start = model_cfg["assistant_start"]
    eot_token = model_cfg["eot_token"]
    model_cfg["generation_kwargs"]["return_tensors"] = True

    if model_cfg["eval_source"] == "checkpoint":
        # checkpoint_dirs = glob(os.path.join(output_dir, "checkpoint-*"))
        checkpoint_dirs = glob(os.path.join("/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts/trl", "checkpoint-*"))
        checkpoint = max(checkpoint_dirs, key=lambda x: int(x.split("checkpoint-")[-1]))
        logger.info(f"Loading model from checkpoint {checkpoint} for evaluation.")
        model = AutoModelForCausalLM.from_pretrained(checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        generator = pipeline(task="text-generation", model=model, tokenizer=tokenizer)
    else:
        hub_model_id = model_cfg["hub_model_id"]
        logger.info(f"Loading model from Hugging Face Hub: {hub_model_id}")
        model = AutoModelForCausalLM.from_pretrained(
            hub_model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            token=os.getenv("HF_TOKEN"),
        )
        processor = AutoProcessor.from_pretrained(hub_model_id, token=os.getenv("HF_TOKEN"))
        generator = pipeline(task="text-generation", model=model, processor=processor)

    assistant_start_len = len(tokenizer(assistant_start)["input_ids"])

    sample_infos = sort_samples_by_label_length(tokenizer)

    results = {}
    cursor = 0
    pbar = tqdm(total=len(sample_infos), desc="Generating")
    while cursor < len(sample_infos):
        dynamic_batch_size = get_batch_size(sample_infos, cursor, assistant_start_len)
        prompts, labels, max_new_tokens, batch_samples = get_batch(
            dynamic_batch_size, sample_infos, cursor, assistant_start_len
        )
        try:
            batch_results = generator(
                prompts,
                max_new_tokens=max_new_tokens,
                batch_size=dynamic_batch_size,
                **model_cfg["generation_kwargs"],
            )
        except torch.cuda.OutOfMemoryError:
            if dynamic_batch_size == 1:
                raise
            logger.warning(
                f"OOM at cursor={cursor} with dynamic_batch_size={dynamic_batch_size}, "
                f"max_new_tokens={max_new_tokens}. Retrying with half batch size."
            )
            torch.cuda.empty_cache()
            dynamic_batch_size = max(1, dynamic_batch_size // 2)
            prompts, labels, max_new_tokens, batch_samples = get_batch(
                dynamic_batch_size, sample_infos, cursor, assistant_start_len
            )
            batch_results = generator(
                prompts,
                max_new_tokens=max_new_tokens,
                batch_size=dynamic_batch_size,
                **model_cfg["generation_kwargs"],
            )

        for sample, label, generation in zip(batch_samples, labels, batch_results):
            generation_item = generation[0] if isinstance(generation, list) else generation
            decoded = tokenizer.decode(generation_item["generated_token_ids"])
            split_response = decoded.split(assistant_start, 1)
            response = split_response[1] if len(split_response) > 1 else decoded
            response = response.split(eot_token, 1)[0]

            dataset, template_name, example_id = sample["templates"].split(";")

            results.setdefault(dataset, {}).setdefault(template_name, {})[int(example_id)] = {
                "response": response,
                "label": label,
            }

        processed = len(batch_samples)
        cursor += processed
        pbar.update(processed)
    pbar.close()

    # with open(f"{output_dir}/generation_results.json", "w") as f:
    with open(
        "/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts/trl/generation_results.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(results, f, indent=4)


if TRAIN:
    train_trl()
else:
    evaluate()
