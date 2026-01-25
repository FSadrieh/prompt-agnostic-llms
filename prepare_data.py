import os
import sys

from datasets import Dataset
from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config
from dotenv import load_dotenv

from src.data.batch_data import Batcher
from src.data.tokenize_data import Tokenizer
from src.data.utils import (
    get_batch_size,
    get_data_mode,
    get_processed_data_path,
    get_tokenized_data_paths,
    log_done,
)
from src.train.utils import wait_for_debugger
from src.train.models import merge_model_config

load_dotenv()


class DataPreparer:
    """Prepares the data by tokenizing and preprocessing it."""

    def __init__(self, cfg: DictConfig):
        if cfg.debug:
            wait_for_debugger(True)

        self.train_data_mode = cfg.train_data_mode
        self.batch_sizes = {
            "train": cfg.train_batch_size,
            "validation": cfg.batch_size_val,
            "test": cfg.batch_size_test,
        }
        self.data_location = os.path.join(cfg.project_dir, "data", cfg.dataset_name)
        self.firstn_datasets = cfg.firstn_datasets
        self.only_tokenize_data = cfg.only_tokenize_data
        self.preprocessing_workers = cfg.preprocessing_workers

        tokenizer = config.instantiate(cfg.tokenizer)
        tokenizer.pad_id = tokenizer.eos_id
        self.tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        self.tokenizer = Tokenizer(
            tokenizer,
            self.tokenizer_name,
            self.data_location,
            cfg.seed,
            self.firstn_datasets,
            self.only_tokenize_data,
            cfg.tokenize_dataset,
            self.preprocessing_workers,
        )

        self.batcher = Batcher(
            tokenizer,
            self.preprocessing_workers,
            cfg.seed,
        )

    def prepare_data(self, split: str) -> Dataset:
        """Prepares the data for the given split by tokenizing and preprocessing it."""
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
        if not os.path.isdir(processed_data_path):
            os.makedirs(processed_data_path, exist_ok=True)

        individual_tokenized_data_path, tokenized_data_path = get_tokenized_data_paths(
            self.data_location,
            self.tokenizer_name,
            data_mode,
            self.firstn_datasets,
            split,
        )
        try:
            tokenized_dataset = Dataset.load_from_disk(tokenized_data_path)
            logger.info(f"Loaded tokenized dataset for {split} from disk.")
        except OSError:
            logger.info(
                f"The tokenized dataset does not exist. Creating tokenized dataset for {split}..."
            )
            tokenized_dataset = self.tokenizer.tokenize_all_datasets(
                split,
                data_mode,
                individual_tokenized_data_path,
            )

            if self.only_tokenize_data:
                logger.info("Only tokenizing data as per configuration. Exiting.")
                return
            tokenized_dataset.save_to_disk(
                tokenized_data_path, num_proc=self.preprocessing_workers
            )
            log_done(tokenized_data_path)

        if self.only_tokenize_data:
            logger.warning(
                "Only tokenizing data is set, but have found tokenized data."
            )
            return

        dataset = self.batcher.batch_data(
            tokenized_dataset, batch_size, data_mode, split == "train"
        )

        dataset.save_to_disk(processed_data_path, num_proc=self.preprocessing_workers)
        log_done(processed_data_path)
        logger.info(f"Saved {split} dataset to {processed_data_path}")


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
