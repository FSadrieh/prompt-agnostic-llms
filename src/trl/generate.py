import argparse
import json
import os
from collections import defaultdict
from glob import glob

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from print_on_steroids import logger
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, pipeline, set_seed
from transformers.pipelines.pt_utils import KeyDataset
from utils import wait_for_debugger


def generate_loop(model_name: str, mode: str):
    logger.info(f"Generating with args: MODEL={model_name} MODE={mode}")
    output_dir = f"/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts/trl/trl-{mode}-{model_name}"
    if os.path.exists(f"{output_dir}/generation_results.json"):
        raise ValueError(
            f"Generation results already exist at {output_dir}/generation_results.json."
            "Please remove them before running evaluation again to avoid overwriting."
        )

    val_dataset = load_from_disk(f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/validation_trl_{mode}/")

    if model_name in ["Qwen-1B", "Llama-1B"]:
        model, processor = get_checkpoint(output_dir)
        generation_kwargs = {"temperature": 0.6, "top_k": 300, "do_sample": True}
        pipe = pipeline(task="text-generation", model=model, tokenizer=processor)
        assistant_start = "assistant\n<think>\n\n</think>\n\n" if model_name == "Qwen-1B" else "assistant<|end_header_id|>\n\n"
        eot_token = "<|im_end|>" if model_name == "Qwen-1B" else "<|eot_id|>"
        # Qwen adds the thinking tokens to the generation which count towards max_new_tokens
        assistant_start_len = 4 if model_name == "Qwen-1B" else 0

        def process(x):
            return processor(x, add_special_tokens=False)["input_ids"]
    else:
        generation_kwargs = {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "do_sample": True}
        pipe = pipeline("text-generation", "google/gemma-4-31B-it", device_map="auto", dtype=torch.bfloat16)
        processor = AutoProcessor.from_pretrained("google/gemma-4-31B-it")
        assistant_start = "<channel|>"
        eot_token = "<turn|>"
        assistant_start_len = 0

        def process(x):
            return processor(text=x, add_special_tokens=False)["input_ids"]

        val_dataset = append_system_prompt(val_dataset)

    val_datasets = split_val_dataset_by_dataset_id(val_dataset)
    predictions = {}
    for dataset_id, val_dataset in val_datasets.items():
        label_length = get_label_length(val_dataset, process)
        generation_kwargs["max_new_tokens"] = label_length + assistant_start_len
        predictions[dataset_id] = defaultdict(dict)
        val_dataset = val_dataset.select(range(min(8, len(val_dataset)))) if args.debug else val_dataset
        for idx, out in enumerate(
            tqdm(
                pipe(KeyDataset(val_dataset, "prompt"), **generation_kwargs, num_workers=8, return_tensors=True),
                desc="Generating",
                total=len(val_dataset),
            )
        ):
            sample = val_dataset[idx]
            generated_text = processor.decode(out[0]["generated_token_ids"], skip_special_tokens=False)
            split_response = generated_text.split(assistant_start, 1)
            response = split_response[1] if len(split_response) > 1 else generated_text
            response = response.split(eot_token, 1)[0]
            sample_dataset_id, template_name, example_id = sample["templates"][0].split(";")
            predictions[sample_dataset_id][template_name][int(example_id)] = {
                "response": response,
                "label": sample["completion"][0]["content"],
            }

        with open(
            f"{output_dir}/generation_results_{dataset_id}.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(predictions, f, indent=4)

    with open(
        f"{output_dir}/generation_results.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(predictions, f, indent=4)


def split_val_dataset_by_dataset_id(val_dataset: Dataset) -> dict[str, Dataset]:
    """We have datasets with different label lengths.
    It does not make sense for a dataset which expects short labels to generate long responses."""
    dataset_id_to_samples = defaultdict(list)
    for idx, sample in tqdm(enumerate(val_dataset), desc="Splitting dataset by ID", total=len(val_dataset)):
        dataset_id = sample["templates"][0].split(";")[0]
        dataset_id_to_samples[dataset_id].append(idx)
    dataset_dict = DatasetDict(
        {dataset_id: val_dataset.select(indices) for dataset_id, indices in dataset_id_to_samples.items()}
    )
    return dataset_dict


def get_label_length(val_dataset: Dataset, process: callable) -> int:
    def label_length_helper(sample):
        return {"label": sample["completion"][0]["content"]}

    val_dataset = val_dataset.map(
        label_length_helper,
        remove_columns=val_dataset.column_names,
    )
    return max(len(p) for p in process(list(val_dataset["label"])))


def append_system_prompt(val_dataset: Dataset) -> Dataset:
    system_prompt = [
        {
            "role": "system",
            "content": "You are a helpful assistant for answering questions.\n"
            "Answer the question as concisely as possible. Do not present your reasoning process, just give the final answer.\n"
            "For example if the question asks if a certain statement is true or false,"
            "just answer with 'true' or 'false' without any further explanation.",
        }
    ]

    def add_system_prompt(sample):
        return {"prompt": system_prompt + sample["prompt"]}

    return val_dataset.map(
        add_system_prompt,
    )


def get_checkpoint(checkpoint_dir: str):
    checkpoint_dirs = glob(os.path.join(checkpoint_dir, "checkpoint-*"))
    checkpoint = max(checkpoint_dirs, key=lambda x: int(x.split("checkpoint-")[-1]))
    logger.info(f"Loading model from checkpoint {checkpoint} for evaluation.")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate TRL models.")
    parser.add_argument("mode", choices=["single", "all"])
    parser.add_argument("model", choices=["Qwen-1B", "Llama-1B", "Gemma-31B"])
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(42)
    os.environ["HF_HOME"] = "/sc/projects/sci-aisc/prompt-agnostic-llms/.cache"
    if args.debug:
        wait_for_debugger(True)
    generate_loop(args.model, args.mode)
