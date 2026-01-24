import os
import json
import socket
import time


def get_tokenized_data_paths(
    data_location: str,
    tokenizer_name: str,
    data_mode: str,
    firstn_datasets: int,
    split: str,
) -> tuple[str, str]:
    """Creates the path for the tokenized data.
    We have the individual datasets saved separately and then one combined dataset under the split directory."""
    individual_tokenized_data_path = (
        f"{data_location}/tokenized_{tokenizer_name}_{data_mode}_{firstn_datasets}"
    )
    tokenized_data_path = os.path.join(individual_tokenized_data_path, split)
    return individual_tokenized_data_path, tokenized_data_path


def get_processed_data_path(
    split: str,
    data_mode: str,
    batch_size: int,
    data_location: str,
    tokenizer_name: str,
    firstn_datasets: int,
) -> str:
    base_path = (
        f"{data_location}/processed_{tokenizer_name}_{data_mode}_{firstn_datasets}"
    )
    return os.path.join(f"{base_path}_{batch_size}", split)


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
