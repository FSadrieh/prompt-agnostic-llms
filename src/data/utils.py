import json
import os
import socket
import time

import torch
from datasets import Dataset
from print_on_steroids import logger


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

    if data_args["trl_mode"] is not None:
        batched_path = os.path.join(dataset_folder, "trl")
    elif data_args["coin_mode"]:
        batched_path = os.path.join(dataset_folder, "coin", tokenizer_name, str(data_args["batch_size"]))
    elif data_args["single_mode"] is not None:
        batched_path = os.path.join(
            dataset_folder,
            "single",
            tokenizer_name,
            str(data_args["batch_size"]),
            data_args["single_mode"],
            "filtered" if data_args["filter_templates"] else "unfiltered",
            data_args["template_mode"],
        )
    else:
        batched_path = os.path.join(dataset_folder, "batched", tokenizer_name, str(data_args["batch_size"]))

    return {
        "raw": os.path.join(dataset_folder, "raw"),
        "tokenized": os.path.join(dataset_folder, "tokenized", tokenizer_name),
        "batched": batched_path,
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
    base_path = os.path.join(
        data_location,
        dataset_name,
        f"{tokenizer_name}_{split}",
    )
    if data_args["filter_templates"]:
        base_path += "_filtered"
    if data_args["template_mode"]:
        base_path += f"_{data_args['template_mode']}"

    if data_args["trl_mode"] is not None:
        return base_path + f"_trl_{data_args['trl_mode']}"
    base_path += f"_{data_args['batch_size']}"
    if data_args["coin_mode"]:
        return base_path + "_coin"
    if data_args["single_mode"] is not None:
        return base_path + f"_{data_args['single_mode']}"
    return base_path


def try_to_load_dataset(data_path: str, split: str, processing_step: str) -> Dataset | None:
    """Function to try to load a dataset from disk.

    The split is only used for logging purposes!"""
    try:
        dataset = Dataset.load_from_disk(data_path)
        logger.info(f"{processing_step} data for {split} exists at {data_path}.")
        return dataset
    except OSError:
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
            if "batches" in examples:
                return {"batches": examples["batches"][:num_majority_templates]}
            return {k: v[:num_majority_templates] for k, v in examples.items()}

    elif template_mode == "other":

        def filter_func(examples):
            if "batches" in examples:
                return {"batches": examples["batches"][num_majority_templates:]}
            return {k: v[num_majority_templates:] for k, v in examples.items()}

    elif "fixed_" in template_mode:
        n = int(template_mode.split("_")[1])
        if "batches" in dataset.column_names:
            num_templates = len(dataset["batches"][0])
        else:
            num_templates = len(dataset[dataset.column_names[0]][0])
        if n > num_templates:
            raise ValueError(f"Requested fixed_{n} templates, but only {num_templates} templates available.")

        def filter_func(examples):
            if "batches" in examples:
                return {"batches": examples["batches"][:n]}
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


def make_labels(example_tokens: list[int], example_prompt: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Makes the label and generation label.
    Both labels only cover the assistant response and the eot token. For the training label we need to set the rest to -100.
    """
    generation_label = example_tokens[len(example_prompt) : -1]
    # We also need to shift the labels one to the left, because the model needs to predict the next token.
    # Therefore we add a -100 at the end of the label. The 2 is for the eos token and for the left shift
    label = torch.tensor([-100] * (len(example_prompt) - 1) + generation_label + [-100] * 2)

    return label, torch.tensor(generation_label)


def padding_helper(to_pad: list[torch.Tensor], pad_token_id: int, pad_right=True) -> torch.Tensor:
    max_len = max(len(t) for t in to_pad)
    if pad_right:
        padded = [torch.nn.functional.pad(t, (0, max_len - t.shape[0]), value=pad_token_id) for t in to_pad]
    else:
        padded = [torch.nn.functional.pad(t, (max_len - t.shape[0], 0), value=pad_token_id) for t in to_pad]
    return torch.stack(padded)
