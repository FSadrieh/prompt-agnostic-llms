import time

from datasets import Dataset
from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.data.batch_data import Batcher
from src.data.download_data import get_dataset
from src.data.tokenizer import BaseTokenizer, get_tokenizer, tokenize_dataset
from src.data.utils import (
    get_individual_dataset_paths,
    write_properties,
)
from src.train.models import merge_model_config

BATCH_MODES = [
    "all",
    "batched",
    "coin",
    "single_one",
    "single_all_random",
    "single_one_template_per_batch",
    "single_all_templates_per_batch",
]


def prepare(
    tokenizer: BaseTokenizer,
    batcher: Batcher,
    data_location: str,
    hf_dataset_id: str,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    overwrite: bool,
    preprocessing_workers: int,
    data_args: dict,
    split: str,
    save_intermediate: bool,
) -> Dataset | dict[str, Dataset]:
    individual_dataset_paths = get_individual_dataset_paths(
        data_location=data_location,
        hf_dataset_id=hf_dataset_id,
        subset=subset,
        split=hf_split,
        tokenizer_name=tokenizer.name,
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
        save_intermediate=save_intermediate,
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

        tokenized_dataset = tokenize_dataset(
            tokenizer,
            raw_dataset,
            templates,
            hf_dataset_id,
            subset,
            individual_dataset_paths,
            preprocessing_workers,
            hf_split=hf_split,
            save_intermediate=save_intermediate,
        )

    if data_args["batch_mode"] == "all":
        modes = {}
        for batch_mode in BATCH_MODES:
            if batch_mode == "all":
                continue
            if batch_mode == "coin":
                data_args["template_mode"] = "majority"
            data_args["batch_mode"] = batch_mode
            individual_dataset_paths = get_individual_dataset_paths(
                data_location=data_location,
                hf_dataset_id=hf_dataset_id,
                subset=subset,
                split=hf_split,
                tokenizer_name=tokenizer.name,
                data_args=data_args,
            )
            modes[batch_mode] = batcher.batch_data(
                tokenized_dataset, individual_dataset_paths, split, data_args, hf_dataset_id, subset
            )
        return modes

    return batcher.batch_data(tokenized_dataset, individual_dataset_paths, split, data_args, hf_dataset_id, subset)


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
    prepare(
        tokenizer=tokenizer,
        batcher=batcher,
        data_location=cfg.data_location,
        hf_dataset_id=cfg.hf_dataset_id,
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
            "batch_mode": cfg.batch_mode,
        },
        split=cfg.split,
        save_intermediate=cfg.save_intermediate,
    )


if __name__ == "__main__":
    run()
