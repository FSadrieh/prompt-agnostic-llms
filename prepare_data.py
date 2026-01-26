import os
import sys

from datasets import Dataset, concatenate_datasets
from dotenv import load_dotenv
from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config
from tqdm import tqdm

from src.data.batch_data import Batcher
from src.data.dataset_definition import DATASETS
from src.data.download_data import get_dataset
from src.data.tokenize_data import Tokenizer
from src.data.utils import (
    get_batch_size,
    get_data_mode,
    get_processed_dataset_path,
    get_tokenized_data_dir,
    log_done,
    try_to_load_dataset,
)
from src.train.models import merge_model_config
from src.train.utils import wait_for_debugger

load_dotenv()


class DataPreparer:
    """Prepares the dataset by tokenizing and preprocessing it.

    Note: This class works on the our dataset level, thus combining multiple datasets into one."""

    def __init__(self, cfg: DictConfig):
        if cfg.debug:
            wait_for_debugger(True)

        self.train_data_mode = cfg.train_data_mode
        self.batch_sizes = {
            "train": cfg.train_batch_size,
            "validation": cfg.batch_size_val,
            "test": cfg.batch_size_test,
        }
        if cfg.dataset_name in ["raw", "tokenized"]:
            raise ValueError(
                "dataset_name cannot be 'raw' or 'tokenized'. Please specify a valid dataset name."
            )
        self.dataset_location = os.path.join(cfg.project_dir, "data", cfg.dataset_name)
        self.raw_data_location = os.path.join(cfg.project_dir, "data", "raw")
        self.tokenized_data_location = os.path.join(
            cfg.project_dir, "data", "tokenized"
        )
        self.firstn_datasets = cfg.firstn_datasets
        self.only_tokenize_data = cfg.only_tokenize_data
        self.preprocessing_workers = cfg.preprocessing_workers
        self.tokenize_dataset = cfg.tokenize_dataset

        tokenizer = config.instantiate(cfg.tokenizer)
        tokenizer.pad_id = tokenizer.eos_id
        self.tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        self.tokenizer = Tokenizer(
            tokenizer,
            self.preprocessing_workers,
        )

        self.batcher = Batcher(
            tokenizer,
            self.preprocessing_workers,
            cfg.seed,
        )

    def prepare_data(self, split: str) -> Dataset:
        """Prepares the data for the given split by tokenizing and preprocessing it."""
        (
            processed_data_path,
            tokenized_data_dir,
            data_mode,
            batch_size,
        ) = self._get_datapaths(split)
        # 1. Check if the data is already processed
        if try_to_load_dataset(processed_data_path, split, "Processed") is not None:
            return

        # 2. We need get the tokenized data, therefore we need to go down to the dataset level
        tokenized_dataset = self.tokenize_individual_datasets(
            split, data_mode, tokenized_data_dir
        )

        if self.only_tokenize_data:
            logger.warning(
                "Only tokenizing data is set, but have found tokenized data."
            )
            return

        # 4. Batch the tokenized dataset
        dataset = self.batcher.batch_data(
            tokenized_dataset, batch_size, data_mode, split == "train"
        )

        # 5. Save the processed dataset
        dataset.save_to_disk(processed_data_path, num_proc=self.preprocessing_workers)
        log_done(processed_data_path)
        logger.info(f"Saved {split} dataset to {processed_data_path}")

    def _get_datapaths(self, split: str) -> tuple[str, str, str, int]:
        data_mode = get_data_mode(split, self.train_data_mode)
        batch_size = get_batch_size(split, self.batch_sizes)
        processed_data_path = get_processed_dataset_path(
            split,
            data_mode,
            batch_size,
            self.dataset_location,
            self.tokenizer_name,
            self.firstn_datasets,
        )
        if not os.path.isdir(processed_data_path):
            os.makedirs(processed_data_path, exist_ok=True)

        tokenized_data_dir = get_tokenized_data_dir(
            self.tokenized_data_location,
            self.tokenizer_name,
            data_mode,
            split,
        )
        return (
            processed_data_path,
            tokenized_data_dir,
            data_mode,
            batch_size,
        )

    def tokenize_individual_datasets(
        self, split: str, data_mode: str, tokenized_data_dir
    ) -> Dataset | None:
        """Handles individual datasets by tokenizing and saving them to disk."""
        dataset_list = []
        individual_datasets = self.get_individual_datasets(split, data_mode)
        for dataset_id, subset, dataset_split, is_old_dataset in tqdm(
            individual_datasets, desc="Iterating over datasets"
        ):
            dataset_path = (
                os.path.join(tokenized_data_dir, dataset_id, subset)
                if subset
                else os.path.join(tokenized_data_dir, dataset_id)
            )
            dataset, templates, already_tokenized = get_dataset(
                dataset_id,
                subset,
                dataset_split,
                is_old_dataset,
                dataset_path,
                self.raw_data_location,
            )
            if already_tokenized:
                logger.info(f"Loaded {dataset_id} dataset from disk.")
                dataset_list.append(dataset)
            else:
                dataset_list.append(
                    self.tokenizer.tokenize_data(
                        dataset, templates, dataset_id, subset, dataset_path
                    )
                )

        if self.only_tokenize_data:
            return None

        # We merge all datasets, shuffle them and save them to disk
        full_dataset = concatenate_datasets(dataset_list)
        del dataset_list
        if data_mode == "single_sample_batch":
            full_dataset = full_dataset.shuffle(seed=self.seed)

        return full_dataset

    def get_individual_datasets(
        self, split: str, data_mode: str
    ) -> list[tuple[str, str | None, str, bool]]:
        """Returns a list of datasets to be processed."""
        if self.tokenize_dataset:
            # If a specific dataset is given we only tokenize this one
            dataset_id, subset, dataset_split, is_old_dataset = (
                self.tokenize_dataset.split(";")
            )
            individual_datasets: list[tuple[str, str | None, str, bool]] = [
                (
                    dataset_id,
                    subset if subset != "None" else None,
                    dataset_split,
                    is_old_dataset == "True",
                )
            ]
        else:
            individual_datasets: list[tuple[str, str | None, str, bool]] = DATASETS[
                split
            ]

        if self.firstn_datasets > 0:
            if self.tokenize_dataset:
                logger.warning(
                    "firstn_datasets is set but tokenize_dataset_id is not -1. Ignoring firstn_datasets."
                )
            else:
                individual_datasets = individual_datasets[: self.firstn_datasets]

        return individual_datasets


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
        - Model-specific overrides are applied from models.py based on model_name
    """
    assert cfg.get("model_name") is not None, (
        "model_name must be specified in the config to merge model-specific configurations."
    )

    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    preparer = DataPreparer(cfg)
    for split in cfg.splits:
        print(f"Preparing {split} data...")
        preparer.prepare_data(split)


if __name__ == "__main__":
    sys.exit(recipe_main())  # type: ignore
