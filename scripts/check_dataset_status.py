import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import os

from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.data.dataset_definition import DATASETS
from src.data.utils import (
    get_batch_size,
    get_data_mode,
    get_processed_data_path,
    get_tokenized_data_path,
)


class CheckDatasetStatus:
    """Checks the status of the dataset preparation."""

    def __init__(self, cfg: DictConfig):
        self.data_location = cfg.data_location
        self.splits = cfg.splits
        self.train_data_mode = cfg.train_data_mode
        self.batch_sizes = {
            "train": cfg.train_batch_size,
            "validation": cfg.batch_size_val,
            "test": cfg.batch_size_test,
        }
        self.tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        self.firstn_datasets = cfg.firstn_datasets

    def check_status(self, split: str) -> None:
        """Checks if the datasets for the specified splits are prepared."""
        data_mode = get_data_mode(split, self.train_data_mode)
        batch_size = get_batch_size(split, self.batch_sizes)
        processed_data_path = get_processed_data_path(
            split,
            data_mode,
            batch_size,
            self.data_location,
            self.tokenizer_name,
            self.firstn_datasets,
        )
        tokenized_data_path = get_tokenized_data_path(
            self.data_location, self.tokenizer_name, data_mode, self.firstn_datasets
        )
        already_processed = os.path.exists(
            os.path.join(processed_data_path, "dataset_info.json")
        )
        if already_processed:
            logger.info(
                f"Processed dataset for {split} already exists at {processed_data_path}."
            )
            return
        logger.warning(
            f"Processed dataset for {split} does not exist at {processed_data_path}."
        )
        already_tokenized = os.path.exists(
            os.path.join(tokenized_data_path, split, "dataset_info.json")
        )
        if already_tokenized:
            logger.info(
                f"Tokenized dataset for {split} already exists at {tokenized_data_path}/{split}."
            )
            return
        logger.warning(
            f"Tokenized dataset for {split} does not exist at {tokenized_data_path}/{split}."
        )

        unprepared_datasets = []
        count = 0
        for dataset_id, subset, _, _ in DATASETS[split]:
            dataset_path = (
                os.path.join(tokenized_data_path, dataset_id, subset)
                if subset
                else os.path.join(tokenized_data_path, dataset_id)
            )
            if not os.path.exists(os.path.join(dataset_path, "dataset_info.json")):
                unprepared_datasets.append((dataset_id, subset))
            count += 1

        if unprepared_datasets:
            logger.warning(f"The following datasets for {split} are not prepared:")
            for dataset_id, subset in unprepared_datasets:
                if subset:
                    logger.warning(f"- {dataset_id} (subset: {subset})")
                else:
                    logger.warning(f"- {dataset_id}")
        else:
            logger.info(f"All {count} datasets for {split} are prepared.")

        logger.info(
            f"Found {count - len(unprepared_datasets)} prepared and {len(unprepared_datasets)} unprepared datasets for {split}."
        )
        logger.info("Dataset status check complete.")


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
    """
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    checker = CheckDatasetStatus(cfg)
    for split in cfg.splits:
        print(f"Checking status of {split} data...")
        checker.check_status(split)


if __name__ == "__main__":
    sys.exit(recipe_main())
