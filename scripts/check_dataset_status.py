import os
import sys
import math

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets import Dataset

from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.data.dataset_definition import DATASETS
from src.data.utils import (
    check_done,
    check_error,
    get_datapaths,
    get_path_with_subset,
    get_processed_shard_path,
)
from src.train.models import merge_model_config


class CheckDatasetStatus:
    """Checks the status of the dataset preparation."""

    def __init__(self, cfg: DictConfig):
        self.data_location = os.path.join(cfg.project_dir, "data")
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
        self.examples_per_shard = cfg.examples_per_shard

        if self.examples_per_shard <= 0:
            raise ValueError(
                "examples_per_shard must be greater than 0. Please set cfg.examples_per_shard to a positive integer."
            )

    def check_status(self, split: str) -> None:
        """Checks if the datasets for the specified splits are prepared."""
        (processed_data_path, tokenized_data_dir, __, batch_size) = get_datapaths(
            self.dataset_name,
            split,
            self.train_data_mode,
            self.batch_sizes,
            self.data_location,
            self.tokenizer_name,
            self.firstn_datasets,
        )

        if self._check_processed_dataset(processed_data_path, split):
            return

        # First we check the status of the tokenized datasets
        unprepared_datasets = []
        logger.info(f"Checking individual datasets for {split}...")
        unprepared_datasets = self._checking_individual_datasets(
            split, tokenized_data_dir
        )

        self._log_unprepared_datasets(unprepared_datasets, split)

        # If everything is tokenized we check the shards for the
        if not unprepared_datasets:
            missing_shards = self._check_missing_shards(
                split=split,
                tokenized_data_dir=tokenized_data_dir,
                processed_data_path=processed_data_path,
            )
            self._log_unprepared_shards(missing_shards, split, batch_size)

        logger.info(f"Dataset status check complete for {split}.")

    def _check_processed_dataset(self, processed_data_path: str, split: str) -> bool:
        """Check if the processed and tokenized datasets exist for the given split."""
        if check_done(processed_data_path):
            logger.info(
                f"Processed dataset for {split} already exists at {processed_data_path}."
            )
            return True
        logger.warning(
            f"Processed dataset for {split} does not exist at {processed_data_path}. Note this is not a problem if all shards exist."
        )
        return False

    def _checking_individual_datasets(
        self, split: str, tokenized_data_dir: str
    ) -> list[tuple[str, str, str, bool, bool]]:
        """Checking the tokenization status of individual datasets.
        Returns:
            - Indicator of all unprepared datasets (hf_dataset_id, subset, hf_split, is_old_dataset)
            - Whether these datasets are downloaded in raw form (raw_exists)
        """
        unprepared_datasets = []
        errors = []
        count = 0
        for hf_dataset_id, subset, hf_split, is_old_dataset in DATASETS[split]:
            # We need to add <hf_dataset_id>/<subset>/<hf_split>/ to the tokenized_data_dir
            tokenized_dataset_path = get_path_with_subset(
                tokenized_data_dir, hf_dataset_id, subset, hf_split
            )
            if not check_done(tokenized_dataset_path):
                raw_exists = check_done(
                    get_path_with_subset(
                        os.path.join(self.data_location, "raw"),
                        hf_dataset_id,
                        subset,
                        hf_split,
                    )
                )
                unprepared_datasets.append(
                    (hf_dataset_id, subset, hf_split, is_old_dataset, raw_exists)
                )
                errors.append(check_error(tokenized_dataset_path))
            count += 1

        # Log unprepared datasets
        if unprepared_datasets:
            logger.warning(f"The following datasets for {split} are not prepared:")
            for dataset, error in zip(unprepared_datasets, errors):
                hf_dataset_id, subset, hf_split, __, raw_exists = dataset
                error = error if error else "No error log found."
                raw_status = "✓ raw downloaded" if raw_exists else "✗ not downloaded"
                logger.warning(
                    f"- {hf_dataset_id} subset: {subset} split: {hf_split} [{raw_status}] error: {error}"
                )

        else:
            logger.info(f"All {count} datasets for {split} are prepared.")

        logger.info(
            f"Found {count - len(unprepared_datasets)} prepared and {len(unprepared_datasets)} unprepared datasets for {split}."
        )
        return unprepared_datasets

    def _count_tokenized_samples(self, split: str, tokenized_data_dir: str) -> int:
        """Count samples in merged tokenized data by summing per-dataset lengths."""
        total = 0
        datasets_for_split = DATASETS[split]
        if self.firstn_datasets > 0:
            datasets_for_split = datasets_for_split[: self.firstn_datasets]

        for hf_dataset_id, subset, hf_split, __ in datasets_for_split:
            tokenized_dataset_path = get_path_with_subset(
                tokenized_data_dir, hf_dataset_id, subset, hf_split
            )
            dataset = Dataset.load_from_disk(tokenized_dataset_path)
            total += len(dataset)

        return total

    def _check_missing_shards(
        self,
        split: str,
        tokenized_data_dir: str,
        processed_data_path: str,
    ) -> list[int]:
        total_samples = self._count_tokenized_samples(split, tokenized_data_dir)
        expected_shard_count = math.ceil(total_samples / self.examples_per_shard)

        logger.info(
            f"Checking batch shards for split={split}: total_samples={total_samples}, examples_per_shard={self.examples_per_shard}, expected_shards={expected_shard_count}."
        )

        missing_shards: list[int] = []
        for shard_id in range(expected_shard_count):
            shard_path = get_processed_shard_path(
                processed_data_path,
                shard_id,
            )
            if not check_done(shard_path):
                missing_shards.append(shard_id)

        if missing_shards:
            logger.warning(
                f"Found {len(missing_shards)} unprocessed shards for split={split}."
            )
        else:
            logger.info(
                f"All {expected_shard_count} batch shards for split={split} are prepared."
            )

        return missing_shards

    def _log_unprepared_datasets(
        self, unprepared_datasets: list[tuple[str, str, str, bool, bool]], split: str
    ) -> None:
        file_name = (
            f"unprepared_datasets/{self.dataset_name}_{self.model_name}_{split}.txt"
        )
        if not unprepared_datasets:
            if os.path.exists(file_name):
                os.remove(file_name)
            return
        with open(file_name, "w") as f:
            for (
                hf_dataset_id,
                subset,
                hf_split,
                is_old_dataset,
                __,
            ) in unprepared_datasets:
                f.write(f"{hf_dataset_id};{subset};{hf_split};{is_old_dataset}\n")

    def _log_unprepared_shards(
        self, shard_ids: list[int], split: str, batch_size: int
    ) -> None:
        file_name = f"unprepared_datasets/{self.dataset_name}_{self.model_name}_{split}_{batch_size}_shards.txt"
        if not shard_ids:
            if os.path.exists(file_name):
                os.remove(file_name)
            return
        with open(file_name, "w") as f:
            for shard_id in shard_ids:
                f.write(f"{shard_id}\n")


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
