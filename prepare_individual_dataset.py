import time
from print_on_steroids import logger
from torchtune import config
from omegaconf import DictConfig
from datasets import Dataset

from src.data.download_data import get_dataset
from src.data.utils import get_individual_dataset_paths, log_done, write_properties
from src.data.tokenize_data import Tokenizer
from src.data.batch_data import Batcher
from src.train.models import merge_model_config


def prepare(
    tokenizer_helper: Tokenizer,
    batcher: Batcher,
    data_location: str,
    hf_dataset_id: str,
    tokenizer_name: str,
    is_training: bool,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    batch_size: int,
) -> Dataset:
    individual_dataset_paths = get_individual_dataset_paths(
        data_location, hf_dataset_id, subset, hf_split, tokenizer_name, batch_size
    )

    dataset, templates, majority_template_count, already_batched, already_tokenized = (
        get_dataset(
            individual_dataset_paths,
            hf_dataset_id,
            subset,
            hf_split,
            is_old_dataset,
        )
    )
    if not dataset:
        raise ValueError(
            f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}."
        )
    if already_batched:
        logger.info(
            f"Loaded batched {hf_dataset_id} dataset from disk. It has {len(dataset)} batches."
        )
        return dataset

    if already_tokenized:
        logger.info(
            f"Loaded tokenized {hf_dataset_id} dataset from disk. It has {len(dataset)} samples."
        )
        tokenized_dataset = dataset
        del dataset
    else:
        raw_dataset = dataset
        del dataset
        if not (templates and majority_template_count):
            raise ValueError(
                f"Templates and majority template count must be provided if the dataset is not already tokenized. Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}."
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
        tokenized_dataset = tokenizer_helper.tokenize_data(
            raw_dataset,
            templates,
            hf_dataset_id,
            subset,
            individual_dataset_paths["tokenized"],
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


@config.parse
def run(cfg: DictConfig) -> None:
    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    tokenizer = config.instantiate(cfg.tokenizer)
    tokenizer_helper = Tokenizer(
        tokenizer,
        cfg.preprocessing_workers,
    )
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
        tokenizer_helper,
        batcher,
        cfg.data_location,
        cfg.hf_dataset_id,
        cfg.tokenizer_name,
        cfg.is_training,
        subset,
        cfg.hf_split,
        cfg.is_old_dataset,
        cfg.batch_size,
    )


if __name__ == "__main__":
    run()
