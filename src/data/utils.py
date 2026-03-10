import json
import os
import socket
import time

from datasets import Dataset
from print_on_steroids import logger


def get_individual_dataset_paths(
    data_location: str,
    hf_dataset_id: str,
    subset: str | None,
    split: str,
    tokenizer_name: str,
    batch_size: int,
) -> dict[str, str]:
    dataset_folder = os.path.join(
        data_location,
        "individual_datasets",
        hf_dataset_id,
        subset if subset else "default",
        split,
    )
    return {
        "raw": os.path.join(dataset_folder, "raw"),
        "tokenized": os.path.join(dataset_folder, "tokenized", tokenizer_name),
        "batched": os.path.join(
            dataset_folder, "batched", tokenizer_name, str(batch_size)
        ),
        "dataset_properties": os.path.join(dataset_folder, "dataset_properties.json"),
    }


def get_processed_dataset_path(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    split: str,
    batch_size: int,
    firstn_datasets: int,
    limit_batches_per_dataset: int,
) -> str:
    """Returns the path for the final processed dataset.
    It follows the structure: data/<dataset_name>/<tokenizer_name>/<split>_<batch_size>_<firstn_datasets>_<limit_batches_per_dataset>"""
    return os.path.join(
        data_location,
        dataset_name,
        tokenizer_name,
        f"{split}_{batch_size}_{firstn_datasets}_{limit_batches_per_dataset}",
    )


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


def write_properties(
    processing_step: str,
    dataset: Dataset,
    properties_path: str,
    batch_size: int | None = None,
):
    """Write properties of the dataset to a json file for debugging and analysis purposes."""
    if processing_step == "raw":
        raw_properties = {
            "raw": {
                "num_samples": len(dataset),
            }
        }
        with open(properties_path, "w") as f:
            json.dump(raw_properties, f, indent=2)
    else:
        with open(properties_path, "r") as f:
            properties = json.load(f)
        if processing_step == "tokenized":
            properties["tokenized"] = {
                "num_samples": len(dataset),
                "num_templates": len(dataset[0]["templates"]),
                "num_examples": len(dataset) * len(dataset[0]["templates"]),
            }
        else:
            properties.setdefault("batched", {})
            properties["batched"][batch_size] = {
                "num_batches": len(dataset),
            }
        with open(properties_path, "w") as f:
            json.dump(properties, f, indent=2)


def read_properties(properties_path: str) -> dict:
    """Read properties of the dataset from a json file."""
    with open(properties_path, "r") as f:
        properties = json.load(f)
    return properties
