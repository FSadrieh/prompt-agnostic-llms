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
    get_tokenized_data_paths,
    check_done,
    check_error,
)
from src.train.models import merge_model_config


class CheckDatasetStatus:
    """Checks the status of the dataset preparation."""

    def __init__(self, cfg: DictConfig):
        self.data_location = os.path.join(cfg.project_dir, "data", cfg.dataset_name)
        self.dataset_name = self.data_location.split("/")[-1]
        self.splits = cfg.splits
        self.train_data_mode = cfg.train_data_mode
        self.batch_sizes = {
            "train": cfg.train_batch_size,
            "validation": cfg.batch_size_val,
            "test": cfg.batch_size_test,
        }
        self.tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        self.firstn_datasets = cfg.firstn_datasets
        self.model_name = cfg.model_name

    def check_status(self, split: str) -> None:
        """Checks if the datasets for the specified splits are prepared."""
        processed_data_path, individual_tokenized_data_path, tokenized_data_path = (
            self._setup_paths(split)
        )

        already_tokenized = self._check_split(
            processed_data_path, tokenized_data_path, split
        )

        unprepared_datasets = []
        if not already_tokenized:
            logger.info(f"Checking individual datasets for {split}...")
            unprepared_datasets = self._checking_individual_datasets(
                split, individual_tokenized_data_path
            )

        # Log unprepared datasets
        self._log(unprepared_datasets, split)

        logger.info(f"Dataset status check complete for {split}.")

    def _setup_paths(self, split: str) -> tuple[str, str, str]:
        """Sets up the paths for processed and tokenized data."""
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
        individual_tokenized_data_path, tokenized_data_path = get_tokenized_data_paths(
            self.data_location,
            self.tokenizer_name,
            data_mode,
            self.firstn_datasets,
            split,
        )
        return processed_data_path, individual_tokenized_data_path, tokenized_data_path

    def _check_split(
        self, processed_data_path: str, tokenized_data_path: str, split: str
    ) -> bool:
        """Check if the processed and tokenized datasets exist for the given split."""
        if check_done(processed_data_path):
            logger.info(
                f"Processed dataset for {split} already exists at {processed_data_path}."
            )
            return True
        logger.warning(
            f"Processed dataset for {split} does not exist at {processed_data_path}."
        )

        if check_done(tokenized_data_path):
            logger.info(
                f"Tokenized dataset for {split} already exists at {tokenized_data_path}."
            )
            return True
        logger.warning(
            f"Tokenized dataset for {split} does not exist at {tokenized_data_path}."
        )
        return False

    def _checking_individual_datasets(
        self, split: str, individual_tokenized_data_path: str
    ) -> list[tuple[str, str, str, bool]]:
        """Checking the tokenization status of individual datasets."""
        unprepared_datasets = []
        errors = []
        count = 0
        for dataset_id, subset, dataset_split, is_old_dataset in DATASETS[split]:
            dataset_path = (
                os.path.join(individual_tokenized_data_path, dataset_id, subset)
                if subset
                else os.path.join(individual_tokenized_data_path, dataset_id)
            )
            if not check_done(dataset_path):
                unprepared_datasets.append(
                    (dataset_id, subset, dataset_split, is_old_dataset)
                )
                errors.append(check_error(dataset_path))
            count += 1

        if unprepared_datasets:
            logger.warning(f"The following datasets for {split} are not prepared:")
            for dataset, error in zip(unprepared_datasets, errors):
                dataset_id, subset, dataset_split, _ = dataset
                error = error if error else "No error log found."
                logger.warning(
                    f"- {dataset_id} subset: {subset} split: {dataset_split} with error: {error}"
                )

        else:
            logger.info(f"All {count} datasets for {split} are prepared.")

        logger.info(
            f"Found {count - len(unprepared_datasets)} prepared and {len(unprepared_datasets)} unprepared datasets for {split}."
        )
        return unprepared_datasets

    def _log(
        self, unprepared_datasets: list[tuple[str, str, str, bool]], split: str
    ) -> None:
        if not unprepared_datasets:
            return
        file_name = f"unprepared_datasets/{self.dataset_name}_{self.model_name}_{split}.txt"
        with open(file_name, "w") as f:
            for (
                dataset_id,
                subset,
                dataset_split,
                is_old_dataset,
            ) in unprepared_datasets:
                f.write(f"{dataset_id};{subset};{dataset_split};{is_old_dataset}\n")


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
    checker = CheckDatasetStatus(cfg)
    for split in cfg.splits:
        print(f"Checking status of {split} data...")
        checker.check_status(split)


if __name__ == "__main__":
    sys.exit(recipe_main())
