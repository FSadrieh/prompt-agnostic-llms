from datasets import Dataset
from print_on_steroids import logger
from promptsource.templates import TemplateCollection
from tqdm import tqdm

from src.data.utils import get_individual_dataset_paths, log_done, try_to_load_dataset


def prepare_individual_dataset_for_trl(
    dataset: Dataset,
    hf_dataset_id: str,
    subset: str | None,
    already_formatted: bool,
    templates: list[tuple[str, TemplateCollection]],
    trl_path: str,
    preprocessing_workers: int,
) -> Dataset:
    def trl_prompt_format(sample: dict) -> dict:
        """Formats a sample for TRL training."""
        sample = {k: v[0] if isinstance(v, list) else v for k, v in sample.items()}
        result = {"templates": [], "prompt": [], "completion": []}

        for template_name, template in templates:
            prompt, label = template.apply(sample)
            result["templates"].append(
                [f"{hf_dataset_id}_{subset if subset else 'default'};{template_name};{sample['example_id']}"]
            )
            result["prompt"].append([{"role": "user", "content": prompt}])
            result["completion"].append([{"role": "assistant", "content": label}])
        # Add a list to keep template together
        result = {k: [v] for k, v in result.items()}
        return result

    if already_formatted:
        logger.info(f"Loaded formatted dataset for TRL from disk. It has {len(dataset)} samples.")
        return dataset

    if "example_id" in dataset.column_names:
        dataset = dataset.remove_columns("example_id")
    dataset = dataset.add_column("example_id", list(range(len(dataset))))
    trl_dataset = dataset.map(
        trl_prompt_format,
        num_proc=preprocessing_workers,
        batched=True,
        batch_size=1,
        remove_columns=dataset.column_names,
        desc="Formatting dataset for TRL",
    )
    trl_dataset.save_to_disk(trl_path, num_proc=preprocessing_workers)
    log_done(trl_path)
    logger.info(f"Formatted dataset for TRL and saved to disk at {trl_path}.")
    return trl_dataset


def get_individual_trl_datasets(
    datasets: list[tuple[str, str | None, str, bool]],
    batch_size: int,
    limit_samples_per_dataset: int | None,
    data_location: str,
    trl_mode: str,
    tokenizer_name: str,
    seed: int,
    preprocessing_workers: int,
) -> list[Dataset]:
    dataset_list = []
    for hf_dataset_id, subset, hf_split, __ in tqdm(datasets, desc="Loading individual datasets"):
        individual_dataset_paths = get_individual_dataset_paths(
            data_location,
            hf_dataset_id,
            subset,
            hf_split,
            tokenizer_name,
            batch_size,
        )
        dataset = try_to_load_dataset(
            individual_dataset_paths["trl"],
            hf_split,
            f"TRL {hf_dataset_id}",
        )
        if not dataset:
            raise ValueError(
                f"Failed to load TRL dataset {hf_dataset_id} with subset {subset} and split {hf_split}. "
                "Make sure to prepare all individual datasets in TRL mode first."
            )
        dataset = dataset.shuffle(seed=seed)
        if limit_samples_per_dataset is not None and limit_samples_per_dataset > 0:
            dataset = dataset.select(
                range(
                    min(
                        limit_samples_per_dataset,
                        len(dataset),
                    )
                )
            )
        dataset = _apply_trl_mode(dataset, trl_mode, preprocessing_workers)
        if trl_mode == "all":
            # If we take all templates we need to shuffle after splitting tempaltes to avoid having all of them clsutered
            dataset = dataset.shuffle(seed=seed)
        dataset_list.append(dataset)
    return dataset_list


def _apply_trl_mode(dataset: Dataset, trl_mode: str, preprocessing_workers: int) -> Dataset:
    if trl_mode == "single":

        def trl_func(batch):
            # We take the first template from each batch
            return {k: [v[0][0]] for k, v in batch.items()}
    elif trl_mode == "all":

        def trl_func(batch):
            # We transform the per sample list to a batch of individual samples to have all templates individually
            return {k: v[0] for k, v in batch.items()}

    else:
        raise ValueError(f"Invalid trl_mode: {trl_mode}. Must be one of 'single' or 'all'.")

    return dataset.map(
        trl_func,
        batched=True,
        batch_size=1,
        num_proc=preprocessing_workers,
        desc=f"Applying TRL mode {trl_mode}",
        remove_columns=dataset.column_names,
        load_from_cache_file=False,
    )
