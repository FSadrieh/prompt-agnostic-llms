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
        "trl": os.path.join(dataset_folder, "trl"),
        "tokenized": os.path.join(dataset_folder, "tokenized", tokenizer_name),
        "batched": os.path.join(dataset_folder, "batched", tokenizer_name, str(batch_size)),
        "properties": os.path.join(dataset_folder, "dataset_properties.json"),
    }


def get_processed_dataset_path(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    split: str,
    batch_size: int,
    trl_mode: str | None = None,
) -> str:
    """Returns the path for the final processed dataset.
    It follows the structure: data/<dataset_name>/<tokenizer_name>_<split>_<batch_size>"""
    return os.path.join(
        data_location,
        dataset_name,
        f"{tokenizer_name}_{split}_{batch_size}" if trl_mode is None else f"{split}_trl_{trl_mode}",
    )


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
    override: bool = False,
):
    """Write properties of the dataset to a json file for debugging and analysis purposes."""
    if not override:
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
