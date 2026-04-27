import time

from datasets import Dataset
from omegaconf import DictConfig
from print_on_steroids import logger
from promptsource.templates import TemplateCollection
from torchtune import config

from src.data.batch_data import Batcher
from src.data.download_data import get_dataset
from src.data.tokenizer import BaseTokenizer, get_tokenizer, tokenize_dataset
from src.data.utils import get_individual_dataset_paths, log_done, write_properties
from src.train.models import merge_model_config


def prepare(
    tokenizer: BaseTokenizer,
    batcher: Batcher,
    data_location: str,
    hf_dataset_id: str,
    tokenizer_name: str,
    is_training: bool,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    batch_size: int,
    override_dataset: bool,
    trl_mode: str | None,
    preprocessing_workers: int,
) -> Dataset:
    individual_dataset_paths = get_individual_dataset_paths(
        data_location, hf_dataset_id, subset, hf_split, tokenizer_name, batch_size
    )

    dataset, templates, majority_template_count, already_batched, already_tokenized = get_dataset(
        individual_dataset_paths,
        hf_dataset_id,
        subset,
        hf_split,
        is_old_dataset,
        override_dataset,
        trl_mode,
    )
    if not dataset:
        raise ValueError(f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}.")

    if trl_mode is not None:
        return trl_prepare(
            dataset,
            hf_dataset_id,
            subset,
            already_tokenized,
            templates,
            individual_dataset_paths["trl"],
            preprocessing_workers,
        )

    if already_batched:
        logger.info(f"Loaded batched {hf_dataset_id} dataset from disk. It has {len(dataset)} batches.")
        return dataset

    if already_tokenized:
        logger.info(f"Loaded tokenized {hf_dataset_id} dataset from disk. It has {len(dataset)} samples.")
        tokenized_dataset = dataset
        del dataset
    else:
        raw_dataset = dataset
        del dataset
        if not (templates and majority_template_count):
            raise ValueError(
                "Templates and majority template count must be provided if the dataset is not already tokenized. "
                f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}."
            )
        write_properties(
            individual_dataset_paths["properties"],
            {
                "raw": {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_samples": len(raw_dataset),
                    "num_templates": len(templates),
                    "num_majority_templates": majority_template_count,
                }
            },
            override=True,
        )
        tokenized_dataset = tokenize_dataset(
            tokenizer,
            raw_dataset,
            templates,
            hf_dataset_id,
            subset,
            individual_dataset_paths["tokenized"],
            preprocessing_workers,
        )
        write_properties(
            individual_dataset_paths["properties"],
            {
                "tokenized": {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_samples": len(tokenized_dataset),
                }
            },
        )

    batched_dataset = batcher.batch_data(
        tokenized_dataset,
        individual_dataset_paths["batched"],
        batch_size,
        is_training,
    )
    write_properties(
        individual_dataset_paths["properties"],
        {
            "batched": {
                str(batch_size): {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_batches": len(batched_dataset),
                }
            }
        },
    )
    return batched_dataset


def trl_prepare(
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


@config.parse
def run(cfg: DictConfig) -> None:
    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    tokenizer = get_tokenizer(cfg.tokenizer)
    batcher = Batcher(
        tokenizer,
        cfg.preprocessing_workers,
        cfg.seed,
    )
    subset = cfg.subset
    if isinstance(subset, str) and subset.lower() in {"none", "null"}:
        subset = None
    if isinstance(subset, int):
        subset = str(subset)
    return prepare(
        tokenizer,
        batcher,
        cfg.data_location,
        cfg.hf_dataset_id,
        cfg.tokenizer_name,
        cfg.is_training,
        subset,
        cfg.hf_split,
        cfg.is_old_dataset,
        cfg.batch_size,
        cfg.override_dataset,
        cfg.trl_mode,
        cfg.preprocessing_workers,
    )


if __name__ == "__main__":
    run()
