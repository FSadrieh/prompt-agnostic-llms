import argparse
import json
import os
import warnings
from collections import defaultdict
from glob import glob

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from print_on_steroids import logger
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, pipeline, set_seed
from transformers.pipelines.pt_utils import KeyDataset


class Generator:
    def __init__(self, model_name: str, mode: str, shard: bool, start_idx: int, get_status: bool):
        logger.info(f"Generating with args: MODEL={model_name} MODE={mode}, SHARD={shard}, START_IDX={start_idx}")

        self.model_name = model_name
        self.mode = mode
        self.shard = shard
        self.get_status = get_status
        self.start_idx = start_idx
        self.predictions = {}

        self.output_dir = f"/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts/trl/trl-{mode}-{model_name}"
        if os.path.exists(f"{self.output_dir}/generation_results.json") and not self.get_status:
            raise ValueError(
                f"Generation results already exist at {self.output_dir}/generation_results.json."
                "Please remove them before running evaluation again to avoid overwriting."
            )

        self.val_dataset = load_from_disk(
            f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/validation_trl_{mode}/"
        )

        if not self.get_status:
            self.setup_model()

        self.split_val_dataset_by_dataset_id()

        warnings.filterwarnings(
            "ignore",
            message=r"Both `max_new_tokens` .* and `max_length`.*",
            category=UserWarning,
        )

    def setup_model(self):
        if self.model_name in ["Qwen-1B", "Llama-1B"]:
            self.model, self.processor = self.get_checkpoint(self.output_dir)
            self.generation_kwargs = {"temperature": 0.6, "top_k": 300, "do_sample": True}
            self.pipe = pipeline(task="text-generation", model=self.model, tokenizer=self.processor)
            self.assistant_start = (
                "assistant\n<think>\n\n</think>\n\n" if self.model_name == "Qwen-1B" else "assistant<|end_header_id|>\n\n"
            )
            self.eot_token = "<|im_end|>" if self.model_name == "Qwen-1B" else "<|eot_id|>"
            # Qwen adds the thinking tokens to the generation which count towards max_new_tokens
            self.assistant_start_len = 4 if self.model_name == "Qwen-1B" else 0

        else:
            self.generation_kwargs = {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "do_sample": True}
            self.pipe = pipeline("text-generation", "google/gemma-4-31B-it", device_map="auto", dtype=torch.bfloat16)
            self.processor = AutoProcessor.from_pretrained("google/gemma-4-31B-it")
            self.assistant_start = "<channel|>"
            self.eot_token = "<turn|>"
            self.assistant_start_len = 0
            self.append_system_prompt()

        self.process = self.make_process_func()

    def make_process_func(self):
        if self.model_name in ["Qwen-1B", "Llama-1B"]:

            def process(x):
                return self.processor(x, add_special_tokens=False)["input_ids"]
        else:

            def process(x):
                return self.processor(text=x, add_special_tokens=False)["input_ids"]

        return process

    def split_val_dataset_by_dataset_id(self):
        """We have datasets with different label lengths.
        It does not make sense for a dataset which expects short labels to generate long responses."""
        dataset_id_to_samples = defaultdict(list)
        for idx, sample in tqdm(enumerate(self.val_dataset), desc="Splitting dataset by ID", total=len(self.val_dataset)):
            dataset_id = sample["templates"][0].split(";")[0]
            dataset_id_to_samples[dataset_id].append(idx)
        self.datasets = DatasetDict(
            {dataset_id: self.val_dataset.select(indices) for dataset_id, indices in dataset_id_to_samples.items()}
        )

    def get_label_length(self, dataset: Dataset) -> int:
        def label_length_helper(sample):
            return {"label": sample["completion"][0]["content"]}

        dataset = dataset.map(
            label_length_helper,
            remove_columns=dataset.column_names,
        )
        return max(len(p) for p in self.process(list(dataset["label"])))

    def append_system_prompt(self):
        system_prompt = [
            {
                "role": "system",
                "content": "You are a helpful assistant for answering questions.\n"
                "Answer the question as concisely as possible. Do not present your reasoning process, "
                "just give the final answer.\nFor example if the question asks if a certain statement is true or false, "
                "just answer with 'true' or 'false' without any further explanation.",
            }
        ]

        def add_system_prompt(sample):
            return {"prompt": system_prompt + sample["prompt"]}

        self.val_dataset = self.val_dataset.map(
            add_system_prompt,
        )

    def get_checkpoint(self, checkpoint_dir: str):
        checkpoint_dirs = glob(os.path.join(checkpoint_dir, "checkpoint-*"))
        checkpoint = max(checkpoint_dirs, key=lambda x: int(x.split("checkpoint-")[-1]))
        logger.info(f"Loading model from checkpoint {checkpoint} for evaluation.")
        model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", dtype=torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
        tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer

    def write_predictions(self, predictions: dict, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(predictions, f, indent=4)

    def generate_loop(self):
        unprepared_datasets = []
        for idx, val_dataset in enumerate(self.datasets.items()):
            dataset_id, val_dataset = val_dataset
            if idx < self.start_idx:
                logger.info(
                    f"Skipping dataset {idx+1}/{len(self.datasets)}: {dataset_id} as it is before the"
                    f" specified start index {self.start_idx}."
                )
                continue
            logger.info(f"Processing dataset {idx+1}/{len(self.datasets)} with ID {dataset_id} and {len(val_dataset)} samples.")

            self.predictions[dataset_id] = defaultdict(dict)
            default_output_dir = f"{self.output_dir}/generation_results_{dataset_id.replace('/', '_')}.json"

            if os.path.exists(default_output_dir):
                logger.info(f"Loading existing predictions from {default_output_dir}")
                with open(default_output_dir, "r", encoding="utf-8") as f:
                    self.predictions[dataset_id] = json.load(f)
                continue
            if self.get_status:
                unprepared_datasets.append((idx, dataset_id))
                continue
            if self.shard:
                # Shard the dataset in 1_000 blocks and generate for each block separately.
                for i in range(0, len(val_dataset), 1000):
                    shard_output_dir = f"{self.output_dir}/generation_results_{dataset_id.replace('/', '_')}_{i//1000 + 1}.json"
                    if os.path.exists(shard_output_dir):
                        with open(shard_output_dir, "r", encoding="utf-8") as f:
                            shard_predictions = json.load(f)
                        for template_name, examples in shard_predictions.items():
                            for example_id, pred in examples.items():
                                self.predictions[dataset_id][template_name][int(example_id)] = pred
                        continue
                    logger.info(
                        f"Generating for shard {i//1000 + 1} of {(len(val_dataset) + 999) // 1000} for dataset ID {dataset_id}."
                    )
                    self.generate_chunk(
                        dataset_id, val_dataset.select(range(i, min(i + 1000, len(val_dataset)))), shard_output_dir
                    )
                self.write_predictions(self.predictions[dataset_id], default_output_dir)
            else:
                self.generate_chunk(dataset_id, val_dataset, default_output_dir)

        if self.get_status:
            for idx, dataset_id in unprepared_datasets:
                logger.info(f"{dataset_id} with id: {idx} is not processed")
            logger.info(f"{len(unprepared_datasets)}/{len(self.datasets)} are unprocessed")
        elif self.start_idx == 0:
            self.write_predictions(self.predictions, f"{self.output_dir}/generation_results.json")

    def generate_chunk(self, dataset_id: str, val_dataset: Dataset, output_dir: str):
        label_length = self.get_label_length(val_dataset)
        self.generation_kwargs["max_new_tokens"] = label_length + self.assistant_start_len
        logger.info(
            f"Generating for dataset ID {dataset_id} with {len(val_dataset)} samples and"
            f" max_new_tokens={self.generation_kwargs['max_new_tokens']}."
        )
        for idx, out in enumerate(
            tqdm(
                self.pipe(KeyDataset(val_dataset, "prompt"), **self.generation_kwargs, num_workers=8, return_tensors=True),
                desc="Generating",
                total=len(val_dataset),
            )
        ):
            sample = val_dataset[idx]
            generated_text = self.processor.decode(out[0]["generated_token_ids"], skip_special_tokens=False)
            split_response = generated_text.split(self.assistant_start, 1)
            response = split_response[1] if len(split_response) > 1 else generated_text
            response = response.split(self.eot_token, 1)[0]
            sample_dataset_id, template_name, example_id = sample["templates"][0].split(";")
            self.predictions[sample_dataset_id][template_name][int(example_id)] = {
                "prompt": " ".join([msg["content"] for msg in sample["prompt"]]),
                "response": response,
                "label": sample["completion"][0]["content"],
            }

        self.write_predictions(self.predictions[dataset_id], output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate TRL models.")
    parser.add_argument("mode", choices=["single", "all"])
    parser.add_argument("model", choices=["Qwen-1B", "Llama-1B", "Gemma-31B"])
    parser.add_argument("--shard", action="store_true")
    parser.add_argument("--get-status", action="store_true")
    parser.add_argument("--start-idx", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(42)
    os.environ["HF_HOME"] = "/sc/projects/sci-aisc/prompt-agnostic-llms/.cache"
    generator = Generator(args.model, args.mode, args.shard, args.start_idx, args.get_status)
    generator.generate_loop()
