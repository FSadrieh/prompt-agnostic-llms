import torch
from datasets import load_from_disk
from print_on_steroids import logger
from torchdata.stateful_dataloader import StatefulDataLoader

from src.data.sanity_check_classes import (
    validate_single_sample_batch,
    validate_single_template_batches,
)
from src.data.utils import get_batch_size, get_data_mode, get_processed_dataset_path


def get_dataloaders(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    firstn_datasets: int,
    run_test: bool,
    train_data_mode: str,
    batch_sizes: dict[str, int],
    sanity_check_dataloading: bool,
) -> list[StatefulDataLoader | None]:
    """Function to get the dataloaders for training, validation and testing.

    Args:
        data_location (str): Location of the data.
        dataset_name (str): Name of the dataset.
        tokenizer_name (str): Name of the tokenizer used in preprocessing.
        firstn_datasets (int): Number of datasets to use. Set to 0 to use all datasets.
        run_test (bool): Whether to only load the test dataloader.
        train_data_mode (str): Data mode for training.
        batch_sizes (dict[str, int]): Batch sizes for train, validation and test.
        sanity_check_dataloading (bool): Whether to perform sanity checks on the dataloaders.
    Returns:
        list[StatefulDataLoader | None]: List containing the train, validation and test dataloaders.
        If run_test is True, the train and validation dataloaders will be None. Else the test dataloader will be None.

    Hint: You must first prepare the data using the prepare_data.py script before using this function.
    """

    dataset_args = {
        "data_location": data_location,
        "dataset_name": dataset_name,
        "tokenizer_name": tokenizer_name,
        "firstn_datasets": firstn_datasets,
    }

    splits = ["test"] if run_test else ["train", "validation"]

    dataloaders = []

    for split in splits:
        data_mode = get_data_mode(split, train_data_mode)
        batch_size = get_batch_size(split, batch_sizes)
        dataset = _get_dataset(
            {
                **dataset_args,
                "split": split,
                "data_mode": data_mode,
                "batch_size": batch_size,
            }
        )
        collator = _get_collator(data_mode, batch_size, sanity_check_dataloading)
        dataloaders.append(
            StatefulDataLoader(
                dataset=dataset,
                batch_size=1,
                collate_fn=collator,
                drop_last=False,
            )
        )

    return [None, None, dataloaders[0]] if run_test else dataloaders + [None]


def _get_dataset(dataset_args: dict) -> None:
    """Function to load the processed dataset from disk."""
    try:
        dataset = load_from_disk(get_processed_dataset_path(**dataset_args))
        logger.info("Successfully loaded processed dataset from disk.")
        return dataset
    except OSError as e:
        raise OSError(
            "Could not load processed dataset! Make sure to prepare it."
        ) from e


def _get_collator(
    data_mode: str,
    batch_size: int,
    sanity_check_dataloading: bool,
):
    """Function to get the collator function for the dataloader based on the data mode."""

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

    def collate_for_single_sample_batch(
        examples: list[dict[str, dict[str, list[list[int | str]]]]],
    ) -> dict[str, torch.Tensor | list[str]]:
        """Collate function for single sample batch data mode. Packs all samples into one batch."""
        batch = _collate(examples[0]["batches"])
        if sanity_check_dataloading:
            validate_single_sample_batch(batch, batch_size)
        return batch

    def collate_for_single_template_batches(
        examples: tuple[dict[str, list[dict[str, list[list[int | str]]]]]],
    ) -> list[dict[str, torch.Tensor | str]]:
        """Collate function for single template batches data mode. Returns a list of batches, one per template."""
        collated_batch = []
        for example in examples[0]["batches"]:
            collated_batch.append(_collate(example))
        if sanity_check_dataloading:
            validate_single_template_batches(collated_batch, batch_size)
        return collated_batch

    return (
        collate_for_single_sample_batch
        if data_mode == "single_sample_batch"
        else collate_for_single_template_batches
    )
