import json
import os
import socket
import time

from datasets import Dataset
from print_on_steroids import logger


def get_datapaths(
    dataset_name: str,
    split: str,
    train_data_mode: str,
    batch_sizes: dict[str, int],
    data_location: str,
    tokenizer_name: str,
    firstn_datasets: int,
    limit_examples_per_dataset: int,
) -> tuple[str, str, str, int]:
    """
    Generates the datapaths for the dataset. Note we are looking at our merge of multiple hf datasets here

    Input:
        - dataset_name: The name of the dataset
        - split: The split for which to get the datapaths (train, validation, test)
        - train_data_mode: The mode for the training data (single_template_batches, single_sample_batches)
        - batch_sizes: A dictionary containing the batch sizes for each split
        - data_location: The base location for data
        - tokenizer_name: The name of the tokenizer used
        - firstn_datasets: The number of datasets to use
        - limit_examples_per_dataset: The maximum number of examples to use per dataset. Set to 0 to use all examples.

    Output:
        - processed_data_path: The path to the final processed dataset for the given split
        - tokenized_data_dir: The directory where the individual tokenized datasets are stored after tokenization
        - data_mode: The data mode for the given split (single_template_batches for validation and test, train_data_mode for train)
        - batch_size: The batch size for the given split
    """
    data_mode = get_data_mode(split, train_data_mode)
    batch_size = get_batch_size(split, batch_sizes)
    processed_data_path = get_processed_dataset_path(
        data_location,
        dataset_name,
        tokenizer_name,
        data_mode,
        split,
        batch_size,
        firstn_datasets,
        limit_examples_per_dataset,
    )
    if not os.path.isdir(processed_data_path):
        os.makedirs(processed_data_path, exist_ok=True)

    tokenized_data_dir = get_tokenized_data_dir(
        data_location,
        tokenizer_name,
    )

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
):
    """Returns the directory for the individual tokenized datasets.
    It follows the structure: data/tokenized/<tokenizer_name>"""
    return os.path.join(tokenized_data_location, tokenizer_name)


def get_processed_dataset_path(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    data_mode: str,
    split: str,
    batch_size: int,
    firstn_datasets: int,
    limit_examples_per_dataset: int,
) -> str:
    """Returns the path for the final processed dataset.
    It follows the structure: data/<dataset_name>/<tokenizer_name>/<data_mode>/<split>_<batch_size>_<firstn_datasets>"""
    return os.path.join(
        data_location,
        dataset_name,
        tokenizer_name,
        data_mode,
        f"{split}_{batch_size}_{firstn_datasets}_{limit_examples_per_dataset}",
    )


def get_processed_shard_path(processed_data_path: str, shard_id: int) -> str:
    """Returns the path for one processed shard.
    It follows the structure: <processed_data_path>_<shard_id>"""
    return f"{processed_data_path}_{shard_id}"


def write_shard_info(
    processed_data_path: str,
    expected_shard_count: int,
    examples_per_shard: int,
    total_samples: int,
) -> None:
    with open(os.path.join(processed_data_path, "SHARD_INFO.json"), "w") as f:
        f.write(
            json.dumps(
                {
                    "expected_shard_count": expected_shard_count,
                    "examples_per_shard": examples_per_shard,
                    "total_samples": total_samples,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "host": socket.gethostname(),
                },
                indent=2,
            )
        )


def read_shard_info(processed_data_path: str) -> dict | None:
    shard_info_path = os.path.join(processed_data_path, "SHARD_INFO.json")
    if not os.path.exists(shard_info_path):
        return None
    with open(shard_info_path, "r") as f:
        return json.load(f)


def try_to_load_dataset(
    data_path: str, split: str, processing_step: str
) -> Dataset | None:
    """Function to try to load a dataset from disk.

    The split is only used for logging purposes!"""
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
