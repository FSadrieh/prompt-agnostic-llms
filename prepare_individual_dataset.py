import time

from datasets import Dataset
from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.data.batch_data import Batcher
from src.data.coin import prepare_coin_data
from src.data.dataset_definition import VAL_REMOVED_TEMPLATES
from src.data.download_data import get_dataset
from src.data.tokenizer import BaseTokenizer, get_tokenizer, tokenize_dataset
from src.data.trl import prepare_individual_dataset_for_trl
from src.data.utils import filter_tokenized_templates, get_individual_dataset_paths, read_properties, write_properties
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
    override: bool,
    trl_mode: str | None,
    coin_mode: bool,
    single_mode: str | None,
    preprocessing_workers: int,
    limit: int | None,
    filter_templates: bool = False,
) -> Dataset:
    individual_dataset_paths = get_individual_dataset_paths(
        data_location, hf_dataset_id, subset, hf_split, tokenizer_name, batch_size, limit, single_mode if is_training else None
    )

    dataset, templates, majority_template_count, already_batched, already_tokenized = get_dataset(
        individual_dataset_paths=individual_dataset_paths,
        hf_dataset_id=hf_dataset_id,
        subset=subset,
        hf_split=hf_split,
        is_old_dataset=is_old_dataset,
        override=override,
        trl_mode=trl_mode,
        coin_mode=coin_mode,
        single_mode=single_mode if is_training else None,
        seed=batcher.seed,
        limit=limit,
    )
    if not dataset:
        raise ValueError(f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}.")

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

        if trl_mode is not None:
            return prepare_individual_dataset_for_trl(
                raw_dataset,
                hf_dataset_id,
                subset,
                already_tokenized,
                templates,
                individual_dataset_paths["trl"],
                preprocessing_workers,
            )

        tokenized_dataset = tokenize_dataset(
            tokenizer,
            raw_dataset,
            templates,
            hf_dataset_id,
            subset,
            individual_dataset_paths["tokenized"],
            preprocessing_workers,
            hf_split=hf_split,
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

    if coin_mode and is_training:
        properties = read_properties(individual_dataset_paths["properties"])
        num_majority_templates = int(properties["raw"]["num_majority_templates"])
        coin_dataset = prepare_coin_data(
            tokenized_dataset,
            individual_dataset_paths["coin"],
            batch_size,
            num_majority_templates,
            preprocessing_workers,
            batcher.seed,
            batcher.finetune_pad_token_id,
            batcher.label_pad_token_id,
        )
        write_properties(
            individual_dataset_paths["properties"],
            {
                "coin": {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_batches": len(coin_dataset),
                }
            },
        )
        return coin_dataset
    if single_mode is not None and is_training:
        if filter_templates:
            removed_uuids = VAL_REMOVED_TEMPLATES.get((hf_dataset_id, subset), set())
            tokenized_dataset = filter_tokenized_templates(tokenized_dataset, removed_uuids, preprocessing_workers)
            single_path = individual_dataset_paths["single_filtered"]
            properties_key = "single_filtered"
        else:
            single_path = individual_dataset_paths["single"]
            properties_key = "single"
        batched_dataset = batcher.batch_single_data(
            tokenized_dataset,
            single_path,
            batch_size,
            is_training,
            single_mode,
        )
        write_properties(
            individual_dataset_paths["properties"],
            {
                properties_key: {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_batches": len(batched_dataset),
                }
            },
        )
        return batched_dataset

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
        tokenizer=tokenizer,
        batcher=batcher,
        data_location=cfg.data_location,
        hf_dataset_id=cfg.hf_dataset_id,
        tokenizer_name=cfg.tokenizer_name,
        is_training=cfg.is_training,
        subset=subset,
        hf_split=cfg.hf_split,
        is_old_dataset=cfg.is_old_dataset,
        batch_size=cfg.batch_size,
        override=cfg.override,
        trl_mode=cfg.trl_mode,
        coin_mode=cfg.coin_mode,
        single_mode=cfg.single_mode,
        preprocessing_workers=cfg.preprocessing_workers,
        limit=cfg.limit,
        filter_templates=cfg.get("filter_templates", False),
    )


if __name__ == "__main__":
    run()
