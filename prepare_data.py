import json
import os
import subprocess
import sys
import time

from datasets import Dataset, concatenate_datasets
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from print_on_steroids import logger
from torchtune import config
from tqdm import tqdm

from prepare_individual_dataset import prepare
from src.data.batch_data import Batcher
from src.data.dataset_definition import DATASETS
from src.data.tokenizer import get_tokenizer
from src.data.utils import (
    get_processed_dataset_path,
    log_done,
    try_to_load_dataset,
)
from src.train.models import merge_model_config
from src.utils import wait_for_debugger

load_dotenv()


class DataPreparer:
    """Prepares the dataset by tokenizing and preprocessing it.

    Note: This class works on the our dataset level, thus combining multiple datasets into one.
    """

    def __init__(self, cfg: DictConfig):
        if cfg.debug:
            wait_for_debugger(True)

        self.cfg = cfg

        ### Shared data args
        self.data_args = {
            "train": {
                "batch_size": cfg.train_batch_size,
                "limit": cfg.limit_samples_per_dataset_split[0],
                "template_mode": cfg.template_mode,
                "filter_templates": cfg.filter_templates,
                "batch_mode": cfg.batch_mode,
            },
            "validation": {
                "batch_size": cfg.val_batch_size,
                "limit": cfg.limit_samples_per_dataset_split[1],
                "template_mode": "all",
                "filter_templates": cfg.filter_templates,
                "batch_mode": "batched",
            },
            "test": {
                "batch_size": cfg.test_batch_size,
                "limit": cfg.limit_samples_per_dataset_split[2],
                "template_mode": "all",
                "filter_templates": cfg.filter_templates,
                "batch_mode": "batched",
            },
        }

        self.data_location = os.path.join(cfg.project_dir, "data")
        self.hf_home = os.path.join(cfg.project_dir, ".cache", "hf_home")
        self.hf_datasets_cache = os.path.join(self.hf_home, "datasets")
        self.hf_hub_cache = os.path.join(self.hf_home, "hub")
        self.transformers_cache = os.path.join(self.hf_home, "transformers")

        ### Individual dataset args
        self.tokenizer = get_tokenizer(cfg.tokenizer)
        self.batcher = Batcher(
            self.tokenizer,
            cfg.preprocessing_workers,
            cfg.seed,
        )

        ### Checks
        if cfg.dataset_name in ["raw", "tokenized", "batched"]:
            raise ValueError("dataset_name cannot be 'raw', 'tokenized', or 'batched'. Please specify a valid dataset name.")

        batch_modes = {
            "all",
            "batched",
            "single_one",
            "single_all_random",
            "single_one_template_per_batch",
            "single_all_templates_per_batch",
            "coin",
            "ppcl",
        }
        if cfg.batch_mode not in batch_modes:
            raise ValueError(f"batch_mode must be one of {batch_modes}.")

        if cfg.batch_mode == "coin" and cfg.train_batch_size % 4 != 0:
            raise ValueError(f"coin requires train_batch_size to be divisible by 4 found {cfg.train_batch_size}.")
        if cfg.batch_mode in ["coin", "ppcl"] and cfg.template_mode != "majority":
            logger.warning(
                f"{cfg.batch_mode} must be used with template_mode 'majority', but got {cfg.template_mode}. "
                "Setting template_mode to 'majority'."
            )
            self.data_args["train"]["template_mode"] = "majority"

    def prepare_data(self, split: str):
        """Prepares the data for the given split by tokenizing and preprocessing it."""

        data_args = self.data_args[split]

        processed_data_path = get_processed_dataset_path(
            data_location=self.data_location,
            dataset_name=self.cfg.dataset_name,
            tokenizer_name=self.tokenizer.name,
            split=split,
            data_args=data_args,
        )

        # Check if the data is already processed
        if try_to_load_dataset(processed_data_path, split, "Processed") is not None and not self.cfg.overwrite:
            logger.info(f"Processed dataset for split={split} already exists. Skipping preparation.")
            return

        # Prepare the individual datasets
        prepared_dataset = self.prepare_individual_datasets(split, data_args)

        self.save_prepared_dataset(prepared_dataset, split, data_args)

    def save_prepared_dataset(self, prepared_dataset: Dataset, split: str, data_args: dict) -> None:
        """Saves the prepared dataset to disk."""
        processed_data_path = get_processed_dataset_path(
            data_location=self.data_location,
            dataset_name=self.cfg.dataset_name,
            tokenizer_name=self.tokenizer.name,
            split=split,
            data_args=data_args,
        )
        prepared_dataset = prepared_dataset.shuffle(seed=self.cfg.seed)
        # Save the processed dataset
        prepared_dataset.save_to_disk(processed_data_path, num_proc=self.cfg.preprocessing_workers)
        log_done(processed_data_path)
        cfg_dict = OmegaConf.to_container(self.cfg, resolve=True)
        cfg_dict["TIME_PREPARED"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(processed_data_path, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2, ensure_ascii=True)

        logger.info(f"Saved {split} dataset to {processed_data_path}")

    def prepare_individual_datasets(self, split: str, data_args: dict) -> Dataset | None:
        """Handles individual datasets by tokenizing and saving them to disk."""
        datasets = DATASETS["all"][split]
        if not datasets:
            logger.info(f"No datasets to prepare for split={split} and idx={self.cfg.idx}. Skipping split.")
            return None

        prepared_datasets = []

        # If we do not launch sbatch jobs we prepare all datasets sequentially to merge them
        for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(datasets, desc="Iterating over datasets"):
            result = prepare(
                tokenizer=self.tokenizer,
                batcher=self.batcher,
                data_location=self.data_location,
                hf_dataset_id=hf_dataset_id,
                subset=subset,
                hf_split=hf_split,
                is_old_dataset=is_old_dataset,
                overwrite=self.cfg.overwrite,
                preprocessing_workers=self.cfg.preprocessing_workers,
                data_args=data_args,
                split=split,
            )
            prepared_datasets.append(result)

        logger.info("All individual datasets are prepared.")
        # Merge datasets
        return concatenate_datasets(prepared_datasets)

@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
        - Model-specific overrides are applied from models.py based on model_name
    """
    assert (
        cfg.get("model_name") is not None
    ), "model_name must be specified in the config to merge model-specific configurations."

    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    preparer = DataPreparer(cfg)
    for split in cfg.splits:
        print(f"Preparing {split} data...")
        preparer.prepare_data(split)


if __name__ == "__main__":
    sys.exit(recipe_main())  # type: ignore
