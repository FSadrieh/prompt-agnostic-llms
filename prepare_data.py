import os
import sys
import math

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
    get_datapaths,
    log_done,
    read_shard_info,
    try_to_load_dataset,
    get_path_with_subset,
    get_processed_shard_path,
    write_shard_info,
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
        self.dataset_name = cfg.dataset_name
        self.data_location = os.path.join(cfg.project_dir, "data")
        self.firstn_datasets = cfg.firstn_datasets
        self.only_tokenize_data = cfg.only_tokenize_data
        self.preprocessing_workers = cfg.preprocessing_workers
        self.tokenize_dataset = cfg.tokenize_dataset
        self.seed = cfg.seed
        self.examples_per_shard = cfg.examples_per_shard
        self.batch_shard_id = cfg.batch_shard_id
        self.limit_examples_per_dataset = cfg.limit_examples_per_dataset

        if self.examples_per_shard <= 0:
            raise ValueError(
                "examples_per_shard must be greater than 0. Please set cfg.examples_per_shard to a positive integer."
            )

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

    def _get_shard_bounds(
        self,
        tokenized_dataset_len: int,
        shard_id: int,
    ) -> tuple[int, int]:
        start_idx = shard_id * self.examples_per_shard
        end_idx = min(start_idx + self.examples_per_shard, tokenized_dataset_len)
        if start_idx >= tokenized_dataset_len:
            raise ValueError(
                f"Invalid batch_shard_id={shard_id} for tokenized dataset length {tokenized_dataset_len} and examples_per_shard={self.examples_per_shard}."
            )
        return start_idx, end_idx

    def prepare_data(self, split: str) -> Dataset:
        """Prepares the data for the given split by tokenizing and preprocessing it."""
        (
            processed_data_path,
            tokenized_data_dir,
            data_mode,
            batch_size,
        ) = get_datapaths(
            self.dataset_name,
            split,
            self.train_data_mode,
            self.batch_sizes,
            self.data_location,
            self.tokenizer_name,
            self.firstn_datasets,
            self.limit_examples_per_dataset,
        )
        # 1. Check if the data is already processed
        if try_to_load_dataset(processed_data_path, split, "Processed") is not None:
            return

        # 2. We need get the tokenized data, therefore we need to go down to the dataset level
        tokenized_dataset = self.tokenize_individual_datasets(
            split, data_mode, tokenized_data_dir
        )
        tokenized_len = len(tokenized_dataset)
        expected_shards = math.ceil(tokenized_len / self.examples_per_shard)

        if not read_shard_info(processed_data_path):
            write_shard_info(
                processed_data_path=processed_data_path,
                expected_shard_count=expected_shards,
                examples_per_shard=self.examples_per_shard,
                total_samples=tokenized_len,
            )

        if self.only_tokenize_data:
            logger.warning(
                "Only tokenizing data is set, but have found tokenized data."
            )
            return

        logger.info(
            f"Wrote shard info for split={split}: total_samples={tokenized_len}, examples_per_shard={self.examples_per_shard}, expected_shards={expected_shards}."
        )

        # 4. Batch the tokenized dataset
        if self.batch_shard_id is not None:
            shard_id = int(self.batch_shard_id)
            if shard_id < 0:
                raise ValueError(
                    f"batch_shard_id must be >= 0, but got {self.batch_shard_id}."
                )

            start_idx, end_idx = self._get_shard_bounds(tokenized_len, shard_id)
            logger.info(
                f"Batching shard {shard_id} for split={split}, sample range [{start_idx}:{end_idx}) out of {tokenized_len}."
            )
            sharded_dataset = tokenized_dataset.select(range(start_idx, end_idx))
            dataset = self.batcher.batch_data(
                sharded_dataset, batch_size, data_mode, split == "train"
            )

            shard_path = get_processed_shard_path(
                processed_data_path,
                shard_id,
            )
            dataset.save_to_disk(shard_path, num_proc=self.preprocessing_workers)
            log_done(shard_path)
            logger.info(
                f"Saved shard {shard_id} dataset for split={split} to {shard_path}"
            )
            return
        else:
            logger.info(
                "Running non-sharded batching path. "
                f"With examples_per_shard={self.examples_per_shard}, this split would have {expected_shards} shards in Slurm array mode."
            )
            dataset = self.batcher.batch_data(
                tokenized_dataset, batch_size, data_mode, split == "train"
            )

        # 5. Save the processed dataset
        dataset.save_to_disk(processed_data_path, num_proc=self.preprocessing_workers)
        log_done(processed_data_path)
        logger.info(f"Saved {split} dataset to {processed_data_path}")

    def tokenize_individual_datasets(
        self, split: str, data_mode: str, tokenized_data_dir
    ) -> Dataset | None:
        """Handles individual datasets by tokenizing and saving them to disk."""
        dataset_list = []
        individual_datasets = self.get_individual_datasets(split)
        for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(
            individual_datasets, desc="Iterating over datasets"
        ):
            # We need to add <hf_dataset_id>/<subset>/<hf_split>/ to the tokenized_data_dir
            tokenized_dataset_path = get_path_with_subset(
                tokenized_data_dir, hf_dataset_id, subset, hf_split
            )
            dataset, templates, already_tokenized = get_dataset(
                tokenized_dataset_path,
                self.data_location,
                hf_dataset_id,
                subset,
                hf_split,
                is_old_dataset,
            )
            if already_tokenized:
                logger.info(f"Loaded {hf_dataset_id} dataset from disk.")
                # For the training and validation data we limit each dataset to only have self.limit_examples_per_dataset examples to keep the diversity high
                if self.limit_examples_per_dataset > 0 and split != "test":
                    logger.info(
                        f"Limiting {hf_dataset_id} dataset from {len(dataset)} to {self.limit_examples_per_dataset} examples after shuffling."
                    )
                    dataset = dataset.shuffle(seed=self.seed).select(range(min(len(dataset), self.limit_examples_per_dataset)))
                dataset_list.append(dataset)
            else:
                dataset_list.append(
                    self.tokenizer.tokenize_data(
                        dataset,
                        templates,
                        hf_dataset_id,
                        subset,
                        tokenized_dataset_path,
                    )
                )

        if self.only_tokenize_data:
            return None

        # We merge all datasets and shuffle them
        full_dataset = concatenate_datasets(dataset_list)
        del dataset_list
        if data_mode in ["single_sample_batch", "only_single_template"]:
            full_dataset = full_dataset.shuffle(seed=self.seed)

        return full_dataset

    def get_individual_datasets(
        self, split: str
    ) -> list[tuple[str, str | None, str, bool]]:
        """Returns a list of datasets to be processed."""
        if self.tokenize_dataset:
            # If a specific dataset is given we only tokenize this one
            dataset_id, subset, hf_split, is_old_dataset = self.tokenize_dataset.split(
                ";"
            )
            individual_datasets: list[tuple[str, str | None, str, bool]] = [
                (
                    dataset_id,
                    subset if subset != "None" else None,
                    hf_split,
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
