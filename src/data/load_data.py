import torch
from datasets import load_from_disk
from print_on_steroids import logger
from torchdata.stateful_dataloader import StatefulDataLoader

from src.data.sanity_check_classes import (
    validate_single_template_batches,
)
from src.data.utils import get_processed_dataset_path


def get_dataloaders(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    firstn_datasets: int,
    limit_examples_per_dataset: int,
    run_test: bool,
    batch_sizes: dict[str, int],
    sanity_check_dataloading: bool,
    test_on_val_data: bool,
) -> dict[str, StatefulDataLoader | None]:
    """Function to get the dataloaders for training, validation and testing.

    Args:
        data_location (str): Location of the data.
        dataset_name (str): Name of the dataset.
        tokenizer_name (str): Name of the tokenizer used in preprocessing.
        firstn_datasets (int): Number of datasets to use. Set to 0 to use all datasets.
        run_test (bool): Whether to only load the test dataloader.
        batch_sizes (dict[str, int]): Batch sizes for train, validation and test.
        sanity_check_dataloading (bool): Whether to perform sanity checks on the dataloaders.
        test_on_val_data (bool): Whether to use validation data for testing.
    Returns:
        dict[str, StatefulDataLoader | None]: Dictionary containing the train, validation and test dataloaders.

    Hint: You must first prepare the data using the prepare_data.py script before using this function.
    """

    dataset_args = {
        "data_location": data_location,
        "dataset_name": dataset_name,
        "tokenizer_name": tokenizer_name,
        "firstn_datasets": firstn_datasets,
        "limit_examples_per_dataset": limit_examples_per_dataset,
    }

    if not run_test:
        splits = ["train", "validation"]
    else:
        splits = ["validation"] if test_on_val_data else ["test"]

    dataloaders = {"train": None, "validation": None, "test": None}

    for split in splits:
        dataset = _get_dataset(
            {
                **dataset_args,
                "split": split,
                "batch_size": batch_sizes[split],
            }
        )
        collator = _get_collator(batch_sizes[split], sanity_check_dataloading)
        dataloaders[split] = StatefulDataLoader(
            dataset=dataset,
            batch_size=1,
            collate_fn=collator,
            drop_last=False,
        )

    return dataloaders


def _get_dataset(dataset_args: dict) -> None:
    """Function to load the processed dataset from disk."""
    processed_data_path = get_processed_dataset_path(**dataset_args)
    try:
        dataset = load_from_disk(processed_data_path)
        logger.info("Successfully loaded processed dataset from disk.")
        return dataset
    except OSError as exc:
        raise OSError(
            "Could not load processed dataset or processed shards! Make sure to prepare it."
        ) from exc


def _get_collator(
    batch_size: int,
    sanity_check_dataloading: bool,
):
    def _collate(
        batch: dict[str, list[list[int | str]]],
    ) -> dict[str, torch.Tensor | list[str]]:
        """Helper function to collate a batch of examples into tensors."""
        templates: list[str] = batch.pop("templates")
        collated_batch: dict[str, torch.Tensor | list[str]] = {
            k: torch.tensor(v) for k, v in batch.items()
        }
        collated_batch["templates"] = templates
        return collated_batch

    def collate(
        examples: tuple[dict[str, list[dict[str, list[list[int | str]]]]]],
    ) -> list[dict[str, torch.Tensor | str]]:
        """Collate function for single template batches data mode. Returns a list of batches, one per template."""
        collated_batch = []
        for example in examples[0]["batches"]:
            collated_batch.append(_collate(example))
        if sanity_check_dataloading:
            validate_single_template_batches(collated_batch, batch_size)
        return collated_batch

    return collate
