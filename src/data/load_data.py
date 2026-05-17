import torch
from datasets import load_from_disk
from print_on_steroids import logger
from torchdata.stateful_dataloader import StatefulDataLoader

from src.data.utils import get_processed_dataset_path


def get_dataloaders(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    run_test: bool,
    batch_sizes: dict[str, int],
    test_on_val_data: bool,
    world_size: int,
    rank: int,
    filter_templates: bool,
    template_mode: str,
    batch_mode: str,
    limits: dict[str, int],
) -> dict[str, StatefulDataLoader | None]:
    """Function to get the dataloaders for training, validation and testing.

    Args:
        data_location (str): Location of the data.
        dataset_name (str): Name of the dataset.
        tokenizer_name (str): Name of the tokenizer used in preprocessing.
        run_test (bool): Whether to only load the test dataloader.
        batch_sizes (dict[str, int]): Batch sizes for train, validation and test.
        test_on_val_data (bool): Whether to use validation data for testing.
        world_size (int): Number of GPUs used for training.
        rank (int): Rank of the current GPU.
    Returns:
        dict[str, StatefulDataLoader | None]: Dictionary containing the train, validation, and test dataloaders.

    Hint: You must first prepare the data using the prepare_data.py script before using this function.
    """

    dataset_args = {
        "data_location": data_location,
        "dataset_name": dataset_name,
        "tokenizer_name": tokenizer_name,
    }

    if not run_test:
        splits = ["train", "validation", "test"]
    else:
        splits = ["validation"] if test_on_val_data else ["test"]

    dataloaders = {"train": None, "validation": None, "test": None}

    for split in splits:
        split_batch_mode = batch_mode if split == "train" else "batched"
        assert (
            batch_sizes[split] % world_size == 0 and batch_sizes[split] >= world_size
        ), f"Batch size for {split} must be divisible by world size and greater/equal than world_size."
        if split_batch_mode == "coin" and (batch_sizes[split] // world_size) % 4 != 0:
            raise ValueError("For CoIN mode, the batch size per GPU must be divisible by 4.")
        dataset = _get_dataset(
            {
                **dataset_args,
                "split": split,
                "data_args": {
                    "batch_size": batch_sizes[split],
                    "template_mode": template_mode if split == "train" else "all",
                    "filter_templates": filter_templates,
                    "batch_mode": split_batch_mode,
                    "limit": limits[split],
                },
            }
        )
        dataloaders[split] = StatefulDataLoader(
            dataset=dataset,
            batch_size=1,
            collate_fn=_get_collator(world_size, rank, split_batch_mode),
            drop_last=False,
        )

    return dataloaders


def _get_dataset(dataset_args: dict) -> None:
    """Function to load the processed dataset from disk."""
    processed_data_path = get_processed_dataset_path(**dataset_args)
    try:
        dataset = load_from_disk(processed_data_path)
        logger.info(f"Successfully loaded processed dataset from {processed_data_path}.")
        return dataset
    except OSError as exc:
        raise OSError(f"Could not load processed dataset from {processed_data_path}! Make sure to prepare it.") from exc


def _get_collator(world_size: int, rank: int, batch_mode: str):
    def _collate_single_template_batch(
        batch: dict[str, list[list[int | str]]],
    ) -> dict[str, torch.Tensor | list[str]]:
        """Helper function to collate a batch of examples into tensors.
        To support DDP we split the batch into sub-batches based on the rank of the GPU."""
        templates: list[str] = batch.pop("templates")
        batch_size_per_gpu = len(templates) // world_size
        batch_start = rank * batch_size_per_gpu
        batch_end = min((rank + 1) * batch_size_per_gpu, len(templates))
        collated_batch: dict[str, torch.Tensor | list[str]] = {
            k: torch.tensor(v[batch_start:batch_end]) for k, v in batch.items()
        }
        collated_batch["templates"] = templates[batch_start:batch_end]
        return collated_batch

    if batch_mode == "batched":

        def collate(
            examples: list[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate function for single template batches data mode. Returns a list of batches, one per template."""
            collated_batch = []
            for example in examples[0]["batches"]:
                collated_batch.append(_collate_single_template_batch(example))
            return collated_batch

    elif batch_mode in ["single", "single_batched"]:

        def collate(
            examples: list[dict[str, dict[str, list[list[int | str]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate function for single template batches data mode. Returns a single batch containing all samples."""
            return [_collate_single_template_batch(examples[0]["batches"])]

    elif batch_mode.startswith("template_idx_"):
        template_idx = int(batch_mode.split("_")[-1])

        def collate(
            examples: list[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate function for single template batches. Returns single batch for the specified template index."""
            # To ensure template_idx is within dataset bounds. we take the last template if the index is too high.
            idx = max(min(template_idx, len(examples[0]["batches"]) - 1), 0)
            return [_collate_single_template_batch(examples[0]["batches"][idx])]

    elif batch_mode == "coin":

        def collate(
            examples: list[dict[str, dict[str, list[list[int]]]]],
        ) -> dict[str, torch.Tensor]:
            """Collate function for CoIN batches data mode. Returns a single batch containing all samples."""
            batch = examples[0]["batches"]
            batch_size_per_gpu = len(batch["labels"]) // world_size
            batch_start = rank * batch_size_per_gpu
            batch_end = min((rank + 1) * batch_size_per_gpu, len(batch["labels"]))
            return {k: torch.tensor(v[batch_start:batch_end]) for k, v in batch.items()}

    else:
        raise ValueError(
            f"Invalid batch mode: {batch_mode}. Must be in 'batched', 'single', 'single_batched', 'template_idx_X' or 'coin'."
        )

    return collate
