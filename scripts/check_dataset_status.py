import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import os

from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.data.dataset_definition import DATASETS
from src.data.utils import check_done, check_error, get_datapaths, get_path_with_subset
from src.train.models import merge_model_config


class CheckDatasetStatus:
    """Checks the status of the dataset preparation."""

    def __init__(self, cfg: DictConfig):
        self.dataset_location = os.path.join(cfg.project_dir, "data", cfg.dataset_name)
        self.raw_data_location = os.path.join(cfg.project_dir, "data", "raw")
        self.tokenized_data_location = os.path.join(
            cfg.project_dir, "data", "tokenized"
        )
        self.train_data_mode = cfg.train_data_mode
        self.batch_sizes = {
            "train": cfg.train_batch_size,
            "validation": cfg.batch_size_val,
            "test": cfg.batch_size_test,
        }
        self.tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        self.firstn_datasets = cfg.firstn_datasets
        self.model_name = cfg.model_name
        self.dataset_name = cfg.dataset_name

    def check_status(self, split: str) -> None:
        """Checks if the datasets for the specified splits are prepared."""
        (processed_data_path, tokenized_data_dir, __, __) = get_datapaths(
            split,
            self.train_data_mode,
            self.batch_sizes,
            self.dataset_location,
            self.tokenizer_name,
            self.firstn_datasets,
            self.tokenized_data_location,
        )

        already_tokenized = self._check_processed_dataset(processed_data_path, split)

        unprepared_datasets = []
        if not already_tokenized:
            logger.info(f"Checking individual datasets for {split}...")
            unprepared_datasets = self._checking_individual_datasets(
                split, tokenized_data_dir
            )

        # Log unprepared datasets
        self._log(unprepared_datasets, split)

        logger.info(f"Dataset status check complete for {split}.")

    def _check_processed_dataset(self, processed_data_path: str, split: str) -> bool:
        """Check if the processed and tokenized datasets exist for the given split."""
        if check_done(processed_data_path):
            logger.info(
                f"Processed dataset for {split} already exists at {processed_data_path}."
            )
            return True
        logger.warning(
            f"Processed dataset for {split} does not exist at {processed_data_path}."
        )
        return False

    def _checking_individual_datasets(
        self, split: str, tokenized_data_dir: str
    ) -> list[tuple[str, str, str, bool, bool]]:
        """Checking the tokenization status of individual datasets."""
        unprepared_datasets = []
        errors = []
        count = 0
        for dataset_id, subset, dataset_split, is_old_dataset in DATASETS[split]:
            dataset_path = get_path_with_subset(
                tokenized_data_dir, dataset_id, subset, split
            )
            raw_dataset_path = get_path_with_subset(
                self.raw_data_location, dataset_id, subset, split
            )
            if not check_done(dataset_path):
                raw_exists = check_done(raw_dataset_path)
                unprepared_datasets.append(
                    (dataset_id, subset, dataset_split, is_old_dataset, raw_exists)
                )
                errors.append(check_error(dataset_path))
            count += 1

        if unprepared_datasets:
            logger.warning(f"The following datasets for {split} are not prepared:")
            for dataset, error in zip(unprepared_datasets, errors):
                dataset_id, subset, dataset_split, __, raw_exists = dataset
                error = error if error else "No error log found."
                raw_status = "✓ raw downloaded" if raw_exists else "✗ not downloaded"
                logger.warning(
                    f"- {dataset_id} subset: {subset} split: {dataset_split} [{raw_status}] error: {error}"
                )

        else:
            logger.info(f"All {count} datasets for {split} are prepared.")

        logger.info(
            f"Found {count - len(unprepared_datasets)} prepared and {len(unprepared_datasets)} unprepared datasets for {split}."
        )
        return unprepared_datasets

    def _log(
        self, unprepared_datasets: list[tuple[str, str, str, bool, bool]], split: str
    ) -> None:
        if not unprepared_datasets:
            return
        file_name = (
            f"unprepared_datasets/{self.dataset_name}_{self.model_name}_{split}.txt"
        )
        with open(file_name, "w") as f:
            for (
                dataset_id,
                subset,
                dataset_split,
                is_old_dataset,
                __,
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
