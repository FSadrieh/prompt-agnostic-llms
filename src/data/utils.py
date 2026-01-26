import json
import os
import socket
import time

from datasets import Dataset
from print_on_steroids import logger


def get_datapaths(
    split: str,
    train_data_mode: str,
    batch_sizes: dict[str, int],
    dataset_location: str,
    tokenizer_name: str,
    firstn_datasets: int,
    tokenized_data_location: str,
) -> tuple[str, str, str, int]:
    data_mode = get_data_mode(split, train_data_mode)
    batch_size = get_batch_size(split, batch_sizes)
    processed_data_path = get_processed_dataset_path(
        split,
        data_mode,
        batch_size,
        dataset_location,
        tokenizer_name,
        firstn_datasets,
    )
    if not os.path.isdir(processed_data_path):
        os.makedirs(processed_data_path, exist_ok=True)

    tokenized_data_dir = get_tokenized_data_dir(
        tokenized_data_location,
        tokenizer_name,
        data_mode,
        split,
    )
    if not os.path.isdir(processed_data_path):
        os.makedirs(processed_data_path, exist_ok=True)
    return (
        processed_data_path,
        tokenized_data_dir,
        data_mode,
        batch_size,
    )


def get_path_with_subset(
    base_path: str, dataset_id: str, subset: str | None, split: str
) -> str:
    """Returns the path for the dataset, considering subset if provided."""
    return (
        os.path.join(base_path, dataset_id, subset, split)
        if subset
        else os.path.join(base_path, dataset_id, split)
    )


def get_tokenized_data_dir(
    tokenized_data_location: str,
    tokenizer_name: str,
    data_mode: str,
    split: str,
):
    """Returns the directory for the individual tokenized datasets."""
    return os.path.join(tokenized_data_location, tokenizer_name, data_mode, split)


def get_processed_dataset_path(
    split: str,
    data_mode: str,
    batch_size: int,
    data_location: str,
    tokenizer_name: str,
    firstn_datasets: int,
) -> str:
    """Returns the path for the final processed dataset."""
    base_path = (
        f"{data_location}/processed_{tokenizer_name}_{data_mode}_{firstn_datasets}"
    )
    return os.path.join(f"{base_path}_{batch_size}", split)


def try_to_load_dataset(
    data_path: str, split: str, processing_step: str
) -> Dataset | None:
    try:
        dataset = Dataset.load_from_disk(data_path)
        logger.info(
            f"{processing_step} data for {split} already exists at {data_path}."
        )
        return dataset
    except OSError:
        logger.info(f"{processing_step} data for {split} does not exist. Preparing...")
        return None


def get_batch_size(split: str, batch_sizes: dict[str, int]) -> int:
    if split == "train":
        return batch_sizes["train"]
    elif split == "validation":
        return batch_sizes["validation"]
    return batch_sizes["test"]


def get_data_mode(split: str, train_data_mode: str) -> str:
    # To keep the validation comparable we always use single template batches for validation and testing
    eval_data_mode = "single_template_batches"
    return train_data_mode if split == "train" else eval_data_mode


def log_done(dataset_path: str):
    """Save a done marker to indicate that the dataset has been processed"""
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
