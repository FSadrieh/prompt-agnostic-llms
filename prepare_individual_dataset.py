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
from src.data.utils import (
    apply_template_mode,
    filter_tokenized_templates,
    get_individual_dataset_paths,
    read_properties,
    write_properties,
)
from src.train.models import merge_model_config


def prepare(
    tokenizer: BaseTokenizer,
    batcher: Batcher,
    data_location: str,
    hf_dataset_id: str,
    tokenizer_name: str,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    overwrite: bool,
    preprocessing_workers: int,
    data_args: dict,
    is_training: bool,
) -> Dataset:
    individual_dataset_paths = get_individual_dataset_paths(
        data_location=data_location,
        hf_dataset_id=hf_dataset_id,
        subset=subset,
        split=hf_split,
        tokenizer_name=tokenizer_name,
        data_args=data_args,
    )

    dataset, templates, majority_template_count, already_batched, already_tokenized = get_dataset(
        individual_dataset_paths=individual_dataset_paths,
        hf_dataset_id=hf_dataset_id,
        subset=subset,
        hf_split=hf_split,
        is_old_dataset=is_old_dataset,
        overwrite=overwrite,
        seed=batcher.seed,
        data_args=data_args,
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
            overwrite=True,
        )

        if data_args["trl_mode"] is not None:
            return prepare_individual_dataset_for_trl(
                raw_dataset,
                hf_dataset_id,
                subset,
                already_tokenized,
                templates,
                individual_dataset_paths["batched"],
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

    if data_args["coin_mode"]:
        properties = read_properties(individual_dataset_paths["properties"])
        num_majority_templates = int(properties["raw"]["num_majority_templates"])
        coin_dataset = prepare_coin_data(
            tokenized_dataset,
            individual_dataset_paths["batched"],
            data_args["batch_size"],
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
    if data_args["single_mode"] is not None:
        if data_args["filter_templates"]:
            removed_uuids = VAL_REMOVED_TEMPLATES.get((hf_dataset_id, subset), set())
            tokenized_dataset = filter_tokenized_templates(tokenized_dataset, removed_uuids, preprocessing_workers)

        if data_args["template_mode"] != "all":
            properties = read_properties(individual_dataset_paths["properties"])
            num_majority_templates = int(properties["raw"]["num_majority_templates"])
            tokenized_dataset = apply_template_mode(
                tokenized_dataset, num_majority_templates, data_args["template_mode"], preprocessing_workers
            )

        batched_dataset = batcher.batch_single_data(
            tokenized_dataset=tokenized_dataset,
            batched_dataset_path=individual_dataset_paths["batched"],
            is_training=is_training,
            batch_size=data_args["batch_size"],
            single_mode=data_args["single_mode"],
        )
        properties_key = f"single_{data_args['single_mode']}_{data_args['template_mode']}_{data_args['filter_templates']}"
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
        data_args["batch_size"],
        is_training,
    )
    write_properties(
        individual_dataset_paths["properties"],
        {
            "batched": {
                str(data_args["batch_size"]): {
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
        tokenizer_name=cfg.tokenizer.name,
        subset=subset,
        hf_split=cfg.hf_split,
        is_old_dataset=cfg.is_old_dataset,
        overwrite=cfg.overwrite,
        preprocessing_workers=cfg.preprocessing_workers,
        data_args={
            "batch_size": cfg.batch_size,
            "limit": cfg.limit,
            "template_mode": cfg.template_mode,
            "filter_templates": cfg.filter_templates,
            "single_mode": cfg.single_mode,
            "coin_mode": cfg.coin_mode,
            "trl_mode": cfg.trl_mode,
        },
        is_training=bool(cfg.hf_split == "train"),
    )


if __name__ == "__main__":
    run()
