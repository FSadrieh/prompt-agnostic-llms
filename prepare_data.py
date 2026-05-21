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

from prepare_individual_dataset import BATCH_MODES, prepare
from src.data.batch_data import Batcher
from src.data.dataset_definition import DATASETS
from src.data.tokenizer import get_tokenizer
from src.data.utils import (
    check_done,
    check_error,
    get_individual_dataset_paths,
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

        if cfg.batch_mode not in BATCH_MODES:
            raise ValueError(f"batch_mode must be one of {BATCH_MODES}.")

        if cfg.batch_mode == "coin" and (cfg.template_mode != "majority" or cfg.train_batch_size % 4 != 0):
            raise ValueError(
                "coin requires template_mode to be 'majority' and train_batch_size to be divisible by 4."
                f"Found template_mode={cfg.template_mode} and train_batch_size={cfg.train_batch_size}."
            )

    def prepare_data(self, split: str):
        """Prepares the data for the given split by tokenizing and preprocessing it."""

        data_args = self.data_args[split]
        # Merge the datasets in some new way (e.g. concatenate and shuffle) and save the merged dataset to disk
        processed_data_path = get_processed_dataset_path(
            data_location=self.data_location,
            dataset_name=self.cfg.dataset_name,
            tokenizer_name=self.tokenizer.name,
            split=split,
            data_args=data_args,
        )

        # Check if the data is already processed
        if (
            try_to_load_dataset(processed_data_path, split, "Processed") is not None
            and not self.cfg.overwrite
            and not data_args["batch_mode"] == "all"
        ):
            logger.info(f"Processed dataset for split={split} already exists. Skipping preparation.")
            return

        # Prepare the individual datasets
        prepared_dataset = self.prepare_individual_datasets(split, data_args)

        if self.cfg.idx is not None or prepared_dataset is None:
            logger.info(f"Prepared dataset for idx={self.cfg.idx} and split={split}.")
            return

        if data_args["batch_mode"] == "all":
            self._merge_all_batch_modes(split, data_args)
        else:
            self.save_prepared_dataset(prepared_dataset, split, data_args)

    def _get_split_datasets(self, split: str) -> list[tuple[str, str | None, str, bool]]:
        """Return the datasets for one split, skipping invalid indexed requests gracefully."""
        datasets = DATASETS["all"][split]
        if self.cfg.idx is None:
            return datasets

        if self.cfg.idx < 0 or self.cfg.idx >= len(datasets):
            logger.info(
                f"Skipping split={split} for idx={self.cfg.idx}: split only has {len(datasets)} datasets defined."
            )
            return []

        return [datasets[self.cfg.idx]]

    def _merge_all_batch_modes(self, split: str, data_args: dict) -> None:
        """Merge individual datasets into one combined dataset per batch_mode.

        Called after all individual datasets are saved to disk. Processes one
        batch_mode at a time so at most 48 datasets are in memory simultaneously.
        """
        datasets_list = self._get_split_datasets(split)
        if not datasets_list:
            logger.info(f"No datasets to merge for split={split} and idx={self.cfg.idx}. Skipping merge.")
            return

        for batch_mode in BATCH_MODES:
            if batch_mode == "all":
                continue
            sub_data_args = data_args.copy()
            sub_data_args["batch_mode"] = batch_mode
            if batch_mode == "coin":
                sub_data_args["template_mode"] = "majority"

            processed_data_path = get_processed_dataset_path(
                data_location=self.data_location,
                dataset_name=self.cfg.dataset_name,
                tokenizer_name=self.tokenizer.name,
                split=split,
                data_args=sub_data_args,
            )
            if check_done(processed_data_path) and not self.cfg.overwrite:
                logger.info(f"Merged {batch_mode} dataset already exists at {processed_data_path}. Skipping.")
                continue

            sub_datasets = []
            for hf_dataset_id, subset, hf_split, _is_old in datasets_list:
                individual_paths = get_individual_dataset_paths(
                    data_location=self.data_location,
                    hf_dataset_id=hf_dataset_id,
                    subset=subset,
                    split=hf_split,
                    tokenizer_name=self.tokenizer.name,
                    data_args=sub_data_args,
                )
                if check_done(individual_paths["batched"]):
                    sub_datasets.append(Dataset.load_from_disk(individual_paths["batched"]))
                else:
                    if batch_mode == "coin":
                        error = check_error(individual_paths["batched"])
                        if error and "num_majority_templates must be at least 3 for CoIN training, but got" in error["error"]:
                            logger.warning(
                                f"Skipping {hf_dataset_id} subset: {subset} split: {hf_split} for CoIN dataset. {error}"
                            )
                            continue
                    raise ValueError(
                        f"Expected individual dataset for {hf_dataset_id} subset: {subset} split: {hf_split} batch_mode: "
                        f"{batch_mode} not found at {individual_paths['batched']}! Cannot merge into 'all' batch mode."
                    )

            if not sub_datasets:
                logger.warning(f"No individual datasets found for batch_mode={batch_mode}. Skipping merge.")
                continue

            merged = concatenate_datasets(sub_datasets)
            del sub_datasets
            self.save_prepared_dataset(merged, split, sub_data_args)
            del merged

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
        datasets = self._get_split_datasets(split)
        if not datasets:
            logger.info(f"No datasets to prepare for split={split} and idx={self.cfg.idx}. Skipping split.")
            return None
        if self.cfg.launch_sbatch and not self.cfg.debug:
            if not self.cfg.save_intermediate:
                raise ValueError("Launching sbatch jobs requires save_intermediate to be True.")
            unfinished_datasets = (
                self._get_individual_unfinished_dataset_names(datasets, split, data_args)
                if not self.cfg.overwrite
                else datasets
            )
            logger.info("Launching sbatch jobs for individual dataset preparation.")
            self._submit_dataset_array_jobs(split, unfinished_datasets, data_args)
            return None

        prepared_datasets = []

        # If we do not launch sbatch jobs we prepare all datasets sequentially to merge them
        for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(reversed(datasets), desc="Iterating over datasets"):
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
                save_intermediate=self.cfg.save_intermediate,
            )
            # Don't accumulate when batch_mode="all" — the return value is a dict of
            # loaded Datasets that the caller never uses, and keeping it alive across 48
            # datasets exhausts file handles when later datasets spawn subprocesses.
            if data_args["batch_mode"] != "all":
                prepared_datasets.append(result)

        logger.info("All individual datasets are prepared.")
        # Merge datasets
        if data_args["batch_mode"] == "all":
            return prepared_datasets

        return concatenate_datasets(prepared_datasets)

    def _get_individual_unfinished_dataset_names(
        self, datasets: list[tuple[str, str | None, str, bool]], split: str, data_args: dict
    ) -> list[tuple[str, str | None, str, bool]]:
        unfinished_datasets = []
        for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(datasets, desc="Iterating over datasets"):
            dataset_path = get_individual_dataset_paths(
                data_location=self.data_location,
                hf_dataset_id=hf_dataset_id,
                subset=subset,
                split=hf_split,
                tokenizer_name=self.tokenizer.name,
                data_args=data_args,
            )["batched"]
            if not check_done(dataset_path):
                if data_args["batch_mode"] == "coin":
                    try:
                        error = check_error(dataset_path)
                        if error and "num_majority_templates must be at least 3 for CoIN training, but got" in error["error"]:
                            logger.warning(
                                f"Skipping {hf_dataset_id} subset: {subset} split: {hf_split} for CoIN dataset. {error}"
                            )
                            continue
                    except Exception as e_inner:
                        logger.error(
                            f"Failed to check error log for {hf_dataset_id} subset: {subset} split: {hf_split}: {e_inner}"
                        )
                unfinished_datasets.append((hf_dataset_id, subset, hf_split, is_old_dataset))
        logger.info(
            f"Status check for split={split}: {len(datasets) - len(unfinished_datasets)}/{len(datasets)} datasets are prepared."
        )
        return unfinished_datasets

    def _submit_dataset_array_jobs(
        self, split: str, datasets: list[tuple[str, str | None, str, bool]], data_args: dict
    ) -> None:
        os.makedirs("unprepared_datasets", exist_ok=True)
        os.makedirs(self.hf_home, exist_ok=True)
        os.makedirs(self.hf_datasets_cache, exist_ok=True)
        os.makedirs(self.hf_hub_cache, exist_ok=True)
        os.makedirs(self.transformers_cache, exist_ok=True)

        todo_file = os.path.join("unprepared_datasets", f"prepare_{self.cfg.dataset_name}_{split}.txt")

        with open(todo_file, "w", encoding="utf-8") as f:
            for hf_dataset_id, subset, hf_split, is_old_dataset in datasets:
                f.write(f"{hf_dataset_id};{subset};{hf_split};{is_old_dataset}\n")

        array_size = len(datasets) - 1
        wrap_cmd = (
            'ENTRY=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TODO_FILE") && '
            "IFS=';' read -r HF_DATASET_ID SUBSET HF_SPLIT IS_OLD_DATASET <<< \"$ENTRY\" && "
            "python prepare_individual_dataset.py "
            "--config cfgs/base_data_config.yaml "
            f"model_name={self.cfg.model_name} "
            f"data_location={self.data_location} "
            f"split={split} "
            'hf_dataset_id="$HF_DATASET_ID" '
            "subset=$SUBSET "
            'hf_split="$HF_SPLIT" '
            "is_old_dataset=$IS_OLD_DATASET "
            f"batch_size={data_args['batch_size']} "
            f"limit={data_args['limit']} "
            f"template_mode={data_args['template_mode']} "
            f"filter_templates={data_args['filter_templates']} "
            f"batch_mode={data_args['batch_mode']} "
        )

        cmd = [
            "sbatch",
            f"--array=0-{array_size}%16",
            (
                "--export="
                f"ALL,TODO_FILE={todo_file},"
                f"HF_HOME={self.hf_home},"
                f"HF_DATASETS_CACHE={self.hf_datasets_cache},"
                f"HF_HUB_CACHE={self.hf_hub_cache},"
                f"HUGGINGFACE_HUB_CACHE={self.hf_hub_cache},"
                f"TRANSFORMERS_CACHE={self.transformers_cache}"
            ),
            f"--job-name=PrepDatasets_{split}",
            "--output=slurm/output/prepare_datasets/%A_%a.out",
            "--error=slurm/error/prepare_datasets/%A_%a.err",
            "--partition=cpu-batch",
            "--account=sci-demelo",
            "--nodes=1",
            f"--cpus-per-task={self.cfg.preprocessing_workers}",
            "--mem=256G",
            "--time=02:00:00",
            "--wrap",
            wrap_cmd,
        ]
        subprocess.run(cmd, check=True)
        logger.info(
            "Hugging Face cache paths for sbatch jobs: "
            f"HF_HOME={self.hf_home}, "
            f"HF_DATASETS_CACHE={self.hf_datasets_cache}, "
            f"HF_HUB_CACHE={self.hf_hub_cache}, "
            f"TRANSFORMERS_CACHE={self.transformers_cache}"
        )
        logger.info(f"Submitted sbatch array job for {len(datasets)} datasets in split={split}.")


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
