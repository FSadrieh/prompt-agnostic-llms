import hashlib
import json

import torch
from datasets import load_from_disk
from print_on_steroids import logger
from torchdata.stateful_dataloader import StatefulDataLoader

from src.data.dataset_definition import DATASETS
from src.data.utils import get_processed_dataset_path, is_all_shuffled_mode

# All hf_split suffixes that appear in dataset names ('{dataset_id}_{subset}_{hf_split}'). Sorted longest-first so
# multi-token splits like 'validation_matched' are stripped before 'validation'.
_KNOWN_HF_SPLITS = sorted(
    {entry[2] for split_dict in DATASETS.values() for entries in split_dict.values() for entry in entries},
    key=len,
    reverse=True,
)

# Datasets already warned about being absent from a single_template_map (warn once instead of every batch).
_WARNED_MISSING_DATASETS: set[str] = set()


def get_dataloaders(
    data_location: str,
    dataset_name: str,
    tokenizer_name: str,
    batch_sizes: dict[str, int],
    world_size: int,
    rank: int,
    train_template_mode: str,
    eval_template_mode: str,
    batch_mode: str,
    limits: dict[str, int],
    seed: int = 0,
    single_template_map_path: str | None = None,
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
        seed (int): Run seed, used by batch_mode 'single_random' to pick one template per dataset deterministically.
        single_template_map_path (str | None): Path to a {dataset_name: template_name} JSON/YAML file, required by
            batch_mode 'single_specific'.
    Returns:
        dict[str, StatefulDataLoader | None]: Dictionary containing the train, validation, and test dataloaders.

    Hint: You must first prepare the data using the src/data/prepare_data.py script before using this function.
    """

    dataset_args = {
        "data_location": data_location,
        "dataset_name": dataset_name,
        "tokenizer_name": tokenizer_name,
    }

    dataloaders = {"train": None, "validation": None, "test": None}

    single_template_map = _load_single_template_map(single_template_map_path) if batch_mode == "single_specific" else None

    for split in dataloaders:
        split_batch_mode = batch_mode if split == "train" else "batched"
        split_template_mode = train_template_mode if split == "train" else eval_template_mode
        dataloading_batch_mode = split_batch_mode if not batch_mode.startswith("single_") else "batched"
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
                    "template_mode": split_template_mode,
                    "batch_mode": dataloading_batch_mode,
                    "limit": limits[split],
                },
            }
        )
        dataloaders[split] = StatefulDataLoader(
            dataset=dataset,
            batch_size=1,
            collate_fn=_get_collator(world_size, rank, split_batch_mode, seed, single_template_map),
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


def _get_collator(
    world_size: int,
    rank: int,
    batch_mode: str,
    seed: int = 0,
    single_template_map: dict[str, str] | None = None,
):
    def _collate_single_template_batch(
        batch: dict[str, list[list[int | str]]],
    ) -> dict[str, torch.Tensor | list[str]]:
        """Helper function to collate a batch of examples into tensors.
        To support DDP we split the batch into sub-batches based on the rank of the GPU."""
        templates = batch.pop("templates", None)
        batch_size_per_gpu = len(batch["labels"]) // world_size
        if batch_size_per_gpu == 0:
            # Batch too small to shard — replicate across all ranks so no examples are lost.
            # Loss and token counts are all-reduced symmetrically, so logged metrics stay correct.
            batch_start, batch_end = 0, len(batch["labels"])
        else:
            batch_start = rank * batch_size_per_gpu
            batch_end = min((rank + 1) * batch_size_per_gpu, len(batch["labels"]))
        collated_batch: dict[str, torch.Tensor | list[str]] = {
            k: torch.tensor(v[batch_start:batch_end]) for k, v in batch.items()
        }
        if templates is not None:
            collated_batch["templates"] = templates[batch_start:batch_end]
        return collated_batch

    if batch_mode in ["batched", "ppcl"]:

        def collate(
            examples: list[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            collated_batch = []
            for example in examples[0]["batches"]:
                collated_batch.append(_collate_single_template_batch(example))
            return collated_batch

    elif batch_mode in ["coin", "one_at_a_time", "all_in_one_batch"] or is_all_shuffled_mode(batch_mode):

        def collate(
            examples: list[dict[str, dict[str, list[list[int | str]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate function for single template batches data mode. Returns a single batch containing all samples."""
            return [_collate_single_template_batch(examples[0]["batches"])]

    elif batch_mode == "single_random":

        def collate(
            examples: list[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate that trains on a single, randomly chosen template per dataset.

            The template is picked deterministically from the seed and the dataset name, so it is
            stable across ranks, gradient-accumulation steps and epochs (every batch of a given
            dataset uses the same template), while different datasets get different templates.
            """
            template_batches = examples[0]["batches"]
            dataset_name = template_batches[0]["templates"][0].split(";")[0]
            idx = _stable_template_index(dataset_name, seed, len(template_batches))
            return [_collate_single_template_batch(template_batches[idx])]

    elif batch_mode == "single_specific":
        if not single_template_map:
            raise ValueError(
                "batch_mode 'single_specific' requires a single_template_map (set single_template_map in the config)."
            )

        def collate(
            examples: list[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate that trains on one manually specified template per dataset.

            single_template_map maps dataset_name -> template_name (e.g. the worst/best template of
            each dataset). Useful to study what happens when only the worst/best template is trained on.
            """
            template_batches = examples[0]["batches"]
            idx = _specific_template_index(template_batches, single_template_map)
            return [_collate_single_template_batch(template_batches[idx])]

    elif batch_mode.startswith("single_"):
        template_idx = int(batch_mode.split("_")[-1])

        def collate(
            examples: list[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            """Collate function for single template batches. Returns single batch for the specified template index."""
            # To ensure template_idx is within dataset bounds. we take the last template if the index is too high.
            idx = max(min(template_idx, len(examples[0]["batches"]) - 1), 0)
            return [_collate_single_template_batch(examples[0]["batches"][idx])]

    else:
        raise ValueError(f"Invalid batch mode: {batch_mode}.")

    return collate


def _stable_template_index(dataset_name: str, seed: int, num_templates: int) -> int:
    """Deterministically map a dataset to one template index in [0, num_templates).

    Uses hashlib (not Python's per-process salted hash) so every rank/process picks the same
    template for a given dataset and seed. Changing the run seed reshuffles the assignment.
    """
    digest = hashlib.sha256(f"{seed}:{dataset_name}".encode()).hexdigest()
    return int(digest, 16) % num_templates


def _specific_template_index(template_batches: list[dict], single_template_map: dict[str, str]) -> int:
    """Return the index of the template requested for this batch's dataset in single_template_map.

    template ids have the format '{dataset_name};{template_name};{example_id}'. We look up the
    dataset of this (single-dataset) batch and match the requested template_name against the
    available per-template batches.
    """
    dataset_name = template_batches[0]["templates"][0].split(";")[0]
    # Accept either the full training dataset name ('..._train') or the split-agnostic base
    # ('{dataset_id}_{subset}'), so the same key works for names taken from test/validation eval results.
    target_template = single_template_map.get(dataset_name) or single_template_map.get(_dataset_base_key(dataset_name))
    if target_template is None:
        # Datasets without an entry (e.g. train-only datasets with no eval-derived template) fall back to the
        # first template, like 'single_0'. This keeps the training set identical to the other methods.
        if dataset_name not in _WARNED_MISSING_DATASETS:
            logger.warning(
                f"single_template_map has no entry for dataset '{dataset_name}' "
                f"(base '{_dataset_base_key(dataset_name)}'); falling back to template index 0."
            )
            _WARNED_MISSING_DATASETS.add(dataset_name)
        return 0
    for idx, template_batch in enumerate(template_batches):
        if template_batch["templates"][0].split(";")[1] == target_template:
            return idx
    available = [template_batch["templates"][0].split(";")[1] for template_batch in template_batches]
    raise ValueError(
        f"Template '{target_template}' specified for dataset '{dataset_name}' is not available. "
        f"Available templates: {available}."
    )


def _dataset_base_key(dataset_name: str) -> str:
    """Strip the trailing hf_split (e.g. '_train', '_validation_matched') from a dataset name.

    Dataset names have the format '{dataset_id}_{subset}_{hf_split}'. The '{dataset_id}_{subset}' base is
    shared across train/validation/test, so stripping the split lets a single mapping key cover every split.
    """
    for split in _KNOWN_HF_SPLITS:
        if dataset_name.endswith(f"_{split}"):
            return dataset_name[: -(len(split) + 1)]
    return dataset_name


def _load_single_template_map(path: str | None) -> dict[str, str]:
    """Load the {dataset_name: template_name} mapping for the 'single_specific' batch mode.

    Supports JSON and YAML files.
    """
    if not path:
        raise ValueError("batch_mode 'single_specific' requires single_template_map to point to a mapping file.")
    with open(path) as f:
        if path.endswith((".yaml", ".yml")):
            import yaml

            return yaml.safe_load(f)
        return json.load(f)
