import json
import os
import re
import socket
import time

import torch
from datasets import Dataset
from print_on_steroids import logger

# 'all_shuffled' uses every available template per example; 'all_shuffled_<n>_templates' caps it at n templates.
_ALL_SHUFFLED_LIMIT_RE = re.compile(r"^all_shuffled_(\d+)_templates$")


def is_all_shuffled_mode(batch_mode: str) -> bool:
    """Whether batch_mode is 'all_shuffled' or a template-limited variant 'all_shuffled_<n>_templates'."""
    return batch_mode == "all_shuffled" or _ALL_SHUFFLED_LIMIT_RE.match(batch_mode) is not None


def get_all_shuffled_template_limit(batch_mode: str) -> int | None:
    """Templates per example to keep for an all_shuffled mode. None ('all_shuffled') means keep all templates."""
    match = _ALL_SHUFFLED_LIMIT_RE.match(batch_mode)
    return int(match.group(1)) if match else None


def get_individual_dataset_paths(
    data_location: str,
    hf_dataset_id: str,
    subset: str | None,
    split: str,
    tokenizer_name: str,
    data_args: dict,
) -> dict[str, str]:
    dataset_folder = os.path.join(
        data_location,
        "individual_datasets",
        hf_dataset_id,
        subset if subset else "default",
        split,
        str(data_args["limit"]) if data_args["limit"] else "full",
    )
    return {
        "raw": os.path.join(dataset_folder, "raw"),
        "tokenized": os.path.join(dataset_folder, "tokenized", tokenizer_name),
        "batched": os.path.join(
            dataset_folder,
            tokenizer_name,
            data_args["batch_mode"],
            str(data_args["batch_size"]),
            "filtered",
            data_args["template_mode"],
        ),
        "properties": os.path.join(dataset_folder, "dataset_properties.json"),
    }


def get_processed_dataset_path(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    split: str,
    data_args: dict,
) -> str:
    """Returns the path for the final processed dataset.
    It follows the base structure: data/<dataset_name>/<tokenizer_name>_<split>_<batch_size>"""
    return os.path.join(
        data_location,
        dataset_name,
        split,
        tokenizer_name,
        data_args["batch_mode"],
        str(data_args["limit"]) if data_args["limit"] else "full",
        str(data_args["batch_size"]),
        "filtered",
        data_args["template_mode"],
    )


def get_grpo_dataset_path(
    data_location: str,
    dataset_name: str,
    split: str,
    limit: int | None,
    num_templates: int,
) -> str:
    """Returns the path for the plain-text GRPO dataset produced by src/data/prepare_grpo_data.py."""
    return os.path.join(
        data_location,
        "grpo",
        dataset_name,
        split,
        str(limit) if limit else "full",
        f"{num_templates}_templates",
    )


def try_to_load_dataset(data_path: str, split: str, processing_step: str) -> Dataset | None:
    """Function to try to load a dataset from disk.

    The split is only used for logging purposes!"""
    try:
        dataset = Dataset.load_from_disk(data_path)
        logger.info(f"{processing_step} data for {split} exists at {data_path}.")
        return dataset
    except (OSError, IndexError):
        logger.info(f"{processing_step} data for {split} does not exist at {data_path}.")
        return None


def log_done(dataset_path: str):
    """Save a done marker to indicate that the dataset has been processed. Also removes any existing error marker."""
    # Remove error marker if it exists
    error_path = os.path.join(dataset_path, "ERROR.json")
    if os.path.exists(error_path):
        logger.warning(f"Removing existing error marker at {error_path} since the dataset processing is now done.")
        os.remove(error_path)

    with open(os.path.join(dataset_path, "DONE.json"), "w") as f:
        f.write(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "host": socket.gethostname(),
                },
                indent=2,
            )
        )


def check_done(dataset_path: str) -> bool:
    """Check if the done marker exists for the dataset"""
    return os.path.exists(os.path.join(dataset_path, "DONE.json"))


def log_error(dataset_path: str, e: Exception):
    """Save an error marker to indicate that an error occurred during processing"""
    with open(os.path.join(dataset_path, "ERROR.json"), "w") as f:
        f.write(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "host": socket.gethostname(),
                    "error": str(e),
                },
                indent=2,
            )
        )


def check_error(dataset_path: str) -> str | None:
    """Check if the error marker exists for the dataset and read the error message"""
    error_path = os.path.join(dataset_path, "ERROR.json")
    if os.path.exists(error_path):
        with open(error_path, "r") as f:
            error_data = json.load(f)
        return error_data
    return None


def write_properties(
    properties_path: str,
    payload: dict,
    overwrite: bool = False,
):
    """Write properties of the dataset to a json file for debugging and analysis purposes."""
    if not overwrite:
        if not os.path.exists(properties_path):
            raise FileNotFoundError(
                f"Properties file not found at {properties_path}. Should be created during the 'raw' processing step."
            )
        with open(properties_path, "r") as f:
            properties = json.load(f)
    else:
        properties = {}

    properties.setdefault("batched", {})

    # Since update is shallow we need to update batched separately
    if "batched" in payload:
        properties["batched"].update(payload["batched"])
        del payload["batched"]
    properties.update(payload)
    with open(properties_path, "w") as f:
        json.dump(properties, f, indent=2)


def read_properties(properties_path: str) -> dict:
    """Read properties of the dataset from a json file."""
    with open(properties_path, "r") as f:
        properties = json.load(f)
    return properties


def get_template_name_from_template_id(template_id: str) -> str:
    """Extract the template name from the template id. The template id has the format
    {dataset_id}_{subset};{template_name};{example_id}"""
    return template_id.split(";")[1]


def filter_tokenized_templates(dataset: Dataset, removed_uuids: set, preprocessing_workers: int) -> Dataset:
    """Remove specific templates from a tokenized dataset (before batching/unpacking).

    Each row stores stacked template lists (tokens, prompt, templates). Templates whose UUID
    appears in removed_uuids are dropped by index. Rows with no remaining templates are removed.
    """
    if not removed_uuids:
        return dataset

    def _drop(example):
        keep = [i for i, t in enumerate(example["templates"]) if t.split(";")[1] not in removed_uuids]
        return {k: [v[i] for i in keep] for k, v in example.items()}

    dataset = dataset.map(
        _drop, batched=False, num_proc=preprocessing_workers, desc="Filtering tokenized templates", load_from_cache_file=False
    )
    dataset = dataset.filter(lambda x: len(x["templates"]) > 0, num_proc=preprocessing_workers, desc="Removing empty samples")
    return dataset


def apply_template_filter(dataset: Dataset, removed_uuids: set, preprocessing_workers: int) -> Dataset:
    """Remove template-group batches by UUID from a standard batched dataset.

    Each batch entry contains examples all from the same template; entire entries are dropped
    when their UUID appears in removed_uuids. Only valid for the standard batched format —
    single_mode filtering must happen earlier via filter_tokenized_templates.
    """
    if not removed_uuids:
        return dataset

    def _filter(example):
        if "batches" not in example:
            return example
        return {"batches": [b for b in example["batches"] if b["templates"][0].split(";")[1] not in removed_uuids]}

    dataset = dataset.map(
        _filter, batched=False, num_proc=preprocessing_workers, desc="Filtering templates", load_from_cache_file=False
    )
    dataset = dataset.filter(lambda x: len(x["batches"]) > 0, num_proc=preprocessing_workers, desc="Removing empty rows")
    return dataset


def apply_template_mode(
    dataset: Dataset, num_majority_templates: int, template_mode: str, preprocessing_workers: int
) -> Dataset:
    if template_mode == "majority":

        def filter_func(examples):
            return {k: v[:num_majority_templates] for k, v in examples.items()}

    elif template_mode == "other":

        def filter_func(examples):
            return {k: v[num_majority_templates:] for k, v in examples.items()}

    elif template_mode.startswith("fixed_"):
        n = int(template_mode.split("_")[1])
        num_templates = len(dataset[dataset.column_names[0]][0])
        if n > num_templates:
            raise ValueError(f"Requested fixed_{n} templates, but only {num_templates} templates available.")

        def filter_func(examples):
            return {k: v[:n] for k, v in examples.items()}

    else:
        raise ValueError(f"Invalid template_mode: {template_mode}. Must be one of 'majority' or 'other'.")

    return dataset.map(
        filter_func,
        batched=False,
        num_proc=preprocessing_workers,
        desc=f"Applying template mode {template_mode}",
        load_from_cache_file=False,
    )


def make_labels(example_tokens: list[int], example_prompt: list[int], eos_token: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Makes the label and generation label.
    Both labels only cover the assistant response and the eot token. For the training label we need to set the rest to -100.
    """
    # We do not want the model to predict the eos_token, which Llama puts there, but not Qwen
    # So if we have a eos_token at the end we mask it from the label
    if example_tokens[-1] == eos_token:
        additional_left_shift = 1
        generation_label = example_tokens[len(example_prompt) : -1]
    else:
        additional_left_shift = 0
        generation_label = example_tokens[len(example_prompt) :]
    # We also need to shift the labels one to the left, because the model needs to predict the next token.
    # Therefore we add a -100 at the end of the label one for the shift and a potential second for the eos_token
    label = torch.tensor([-100] * (len(example_prompt) - 1) + generation_label + [-100] * (1 + additional_left_shift))

    return label, torch.tensor(generation_label)


def pad_answer_choices(answer_choices_list: list[list[list[int]]], pad_token_id: int) -> torch.Tensor:
    """Pads a ragged list of answer choice token sequences to a 3D tensor [batch_size, num_choices, max_seq_len].

    Each sequence is left-padded (padding prepended) so real tokens are flush-right, consistent with prompt padding.
    """
    num_choices = max(len(choices) for choices in answer_choices_list)
    max_seq_len = max(len(tok) for choices in answer_choices_list for tok in choices)
    result = torch.full((len(answer_choices_list), num_choices, max_seq_len), pad_token_id, dtype=torch.long)
    for i, choices in enumerate(answer_choices_list):
        for j, tok in enumerate(choices):
            result[i, j, max_seq_len - len(tok) :] = torch.tensor(tok)
    return result


def padding_helper(to_pad: list[torch.Tensor], pad_token_id: int, pad_right=True) -> torch.Tensor:
    max_len = max(len(t) for t in to_pad)
    if pad_right:
        padded = [torch.nn.functional.pad(t, (0, max_len - t.shape[0]), value=pad_token_id) for t in to_pad]
    else:
        padded = [torch.nn.functional.pad(t, (max_len - t.shape[0], 0), value=pad_token_id) for t in to_pad]
    return torch.stack(padded)
