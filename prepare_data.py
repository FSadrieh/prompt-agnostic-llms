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
    check_done,
    check_error,
    get_individual_dataset_paths,
    get_processed_dataset_path,
    log_done,
    read_properties,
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
        self.batch_sizes = {
            "train": cfg.train_batch_size,
            "validation": cfg.val_batch_size,
            "overlapping_val": cfg.val_batch_size,
            "test": cfg.test_batch_size,
        }
        self.limit_batches_per_dataset_split = {
            "train": cfg.limit_batches_per_dataset_split[0],
            "validation": cfg.limit_batches_per_dataset_split[1],
            "overlapping_val": cfg.limit_batches_per_dataset_split[2],
            "test": cfg.limit_batches_per_dataset_split[3],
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
        self.only_get_status = cfg.get("only_get_status", False)

        ### Merged dataset args
        if cfg.dataset_name in ["raw", "tokenized", "batched"]:
            raise ValueError("dataset_name cannot be 'raw', 'tokenized', or 'batched'. Please specify a valid dataset name.")

    def prepare_data(self, split: str):
        """Prepares the data for the given split by tokenizing and preprocessing it."""

        if self.cfg.should_prepare_individual_datasets or self.only_get_status:
            # We prepare the underlying individual datasets
            self.prepare_individual_datasets(split)
            return

        # Merge the datasets in some new way (e.g. concatenate and shuffle) and save the merged dataset to disk
        processed_data_path = get_processed_dataset_path(
            self.data_location,
            self.cfg.dataset_name,
            self.tokenizer.name,
            split,
            self.batch_sizes[split],
            self.cfg.trl_mode,
        )

        # Check if the data is already processed
        if try_to_load_dataset(processed_data_path, split, "Processed") is not None:
            logger.info(f"Processed dataset for split={split} already exists. Skipping preparation.")
            return

        # Here we can insert more filtering for now we only concatenate
        if self.cfg.trl_mode is not None:
            prepared_dataset = concatenate_datasets(
                self._get_individual_trl_datasets(
                    DATASETS[self.cfg.individual_dataset_list][split],
                    self.batch_sizes[split],
                    self.limit_batches_per_dataset_split[split],
                )
            )
        else:
            prepared_dataset = concatenate_datasets(
                self._get_individual_datasets(
                    DATASETS[self.cfg.individual_dataset_list][split],
                    self.batch_sizes[split],
                    self.limit_batches_per_dataset_split[split],
                )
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

    def prepare_individual_datasets(self, split: str):
        """Handles individual datasets by tokenizing and saving them to disk."""
        # We always prepare all datasets (DATASET["all"]) all other dataset in dataset_definitions.py are subset of this one
        unfinished_datasets = self._get_individual_unfinished_dataset_names(DATASETS["all"][split], split)
        if self.only_get_status:
            return
        if self.cfg.override_dataset:
            logger.warning("Overriding already prepared datasets. This is usually not what you want!")
            unfinished_datasets = DATASETS["all"][split]

        if self.cfg.launch_sbatch and unfinished_datasets:
            logger.info("Launching sbatch jobs for individual dataset preparation.")
            self._submit_dataset_array_jobs(split, unfinished_datasets)

            while unfinished_datasets:
                time.sleep(60 * 5)  # Check every 5 minutes
                unfinished_datasets = self._get_individual_unfinished_dataset_names(DATASETS["all"][split], split)

        # If we do not launch sbatch jobs we prepare all datasets sequentially to merge them
        else:
            for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(unfinished_datasets, desc="Iterating over datasets"):
                prepare(
                    tokenizer=self.tokenizer,
                    batcher=self.batcher,
                    data_location=self.data_location,
                    hf_dataset_id=hf_dataset_id,
                    tokenizer_name=self.tokenizer.name,
                    is_training=bool(split == "train"),
                    subset=subset,
                    hf_split=hf_split,
                    is_old_dataset=is_old_dataset,
                    batch_size=self.batch_sizes[split],
                    override_dataset=self.cfg.override_dataset,
                    trl_mode=self.cfg.trl_mode,
                    preprocessing_workers=self.cfg.preprocessing_workers,
                )

        logger.info("All individual datasets are prepared.")

    def _get_individual_unfinished_dataset_names(
        self, datasets: list[tuple[str, str | None, str, bool]], split: str
    ) -> list[tuple[str, str | None, str, bool]]:
        unfinished_datasets = []
        for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(datasets, desc="Iterating over datasets"):
            dataset_paths = get_individual_dataset_paths(
                self.data_location,
                hf_dataset_id,
                subset,
                hf_split,
                self.tokenizer.name,
                self.batch_sizes[split],
            )
            dataset_path = dataset_paths["batched"] if self.cfg.trl_mode is None else dataset_paths["trl"]
            if not check_done(dataset_path):
                unfinished_datasets.append((hf_dataset_id, subset, hf_split, is_old_dataset))
                if self.cfg.get("only_get_status", False):
                    error = check_error(dataset_path)
                    error = f"Error: {error}" if error else "No error log found."
                    logger.warning(f"Unprepared: {hf_dataset_id} subset: {subset} split: {hf_split}. {error}")
        logger.info(
            f"Status check for split={split}: {len(datasets) - len(unfinished_datasets)}/{len(datasets)} datasets are prepared."
        )
        return unfinished_datasets

    def _submit_dataset_array_jobs(self, split: str, datasets: list[tuple[str, str | None, str, bool]]) -> None:
        os.makedirs("unprepared_datasets", exist_ok=True)
        os.makedirs(self.hf_home, exist_ok=True)
        os.makedirs(self.hf_datasets_cache, exist_ok=True)
        os.makedirs(self.hf_hub_cache, exist_ok=True)
        os.makedirs(self.transformers_cache, exist_ok=True)

        todo_file = os.path.join("unprepared_datasets", f"prepare_{self.cfg.dataset_name}_{split}.txt")

        with open(todo_file, "w", encoding="utf-8") as f:
            for hf_dataset_id, subset, hf_split, is_old_dataset in datasets:
                f.write(f"{hf_dataset_id};{subset};{hf_split};{is_old_dataset}\n")

        batch_size = self.batch_sizes[split]
        array_size = len(datasets) - 1
        wrap_cmd = (
            'ENTRY=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TODO_FILE") && '
            "IFS=';' read -r HF_DATASET_ID SUBSET HF_SPLIT IS_OLD_DATASET <<< \"$ENTRY\" && "
            "python prepare_individual_dataset.py "
            "--config cfgs/base_data_config.yaml "
            f"model_name={self.cfg.model_name} "
            f"data_location={self.data_location} "
            f"tokenizer_name={self.tokenizer.name} "
            f"is_training={bool(split == 'train')} "
            'hf_dataset_id="$HF_DATASET_ID" '
            "subset=$SUBSET "
            'hf_split="$HF_SPLIT" '
            "is_old_dataset=$IS_OLD_DATASET "
            f"batch_size={batch_size} "
            f"preprocessing_workers={self.cfg.preprocessing_workers} "
            f"seed={self.cfg.seed} "
            f"override_dataset={self.cfg.override_dataset}"
        )
        # Due to the null/None confusion
        if self.cfg.trl_mode is not None:
            wrap_cmd += f" trl_mode={self.cfg.trl_mode}"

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
            "--time=24:00:00",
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

    def _get_individual_datasets(
        self,
        datasets: list[tuple[str, str | None, str, bool]],
        batch_size: int,
        limit_batches_per_dataset: int | None,
    ) -> list[Dataset]:
        dataset_list = []
        for hf_dataset_id, subset, hf_split, __ in tqdm(datasets, desc="Loading individual datasets"):
            individual_dataset_paths = get_individual_dataset_paths(
                self.data_location,
                hf_dataset_id,
                subset,
                hf_split,
                self.tokenizer.name,
                batch_size,
            )
            try:
                properties = read_properties(individual_dataset_paths["properties"])
                num_majority_templates = int(properties["raw"]["num_majority_templates"])
                num_templates = int(properties["raw"]["num_templates"])
                if num_majority_templates < 2:
                    raise ValueError(
                        f"The dataset ({hf_dataset_id};{subset};{hf_split}) has only {num_majority_templates} "
                        " majority templates it should not have been prepared."
                    )
                if num_templates - num_majority_templates < 1 and self.cfg.template_mode == "other":
                    raise ValueError(
                        f"The dataset ({hf_dataset_id};{subset};{hf_split}) has only {num_templates - num_majority_templates} "
                        "other templates. You cannot use template_mode 'other' for this dataset."
                    )
                dataset = try_to_load_dataset(
                    individual_dataset_paths["batched"],
                    hf_split,
                    f"Batched {hf_dataset_id}",
                )
                if not dataset:
                    raise ValueError("Batched dataset not found.")
            except Exception as e:
                raise ValueError(
                    f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}. "
                    "Make sure to prepare all individual datasets first."
                ) from e
            # Limit the number of batches if specified in the config for faster experimentation
            dataset = dataset.shuffle(seed=self.cfg.seed)
            if limit_batches_per_dataset is not None and limit_batches_per_dataset > 0:
                dataset = dataset.select(
                    range(
                        min(
                            limit_batches_per_dataset,
                            len(dataset),
                        )
                    )
                )
            # Filter the dataset based on the template_mode
            if self.cfg.template_mode != "all":
                dataset = self._apply_template_mode(dataset, num_majority_templates)
            dataset_list.append(dataset)
        return dataset_list

    def _apply_template_mode(self, dataset: Dataset, num_majority_templates: int) -> Dataset:
        if self.cfg.template_mode == "majority":

            def filter_func(x):
                return {"batches": x["batches"][:num_majority_templates]}

        elif self.cfg.template_mode == "other":

            def filter_func(x):
                return {"batches": x["batches"][num_majority_templates:]}

        else:
            raise ValueError(f"Invalid template_mode: {self.cfg.template_mode}. Must be one of 'majority' or 'other'.")

        return dataset.map(
            filter_func,
            batched=False,
            num_proc=self.cfg.preprocessing_workers,
            desc=f"Applying template mode {self.cfg.template_mode}",
            load_from_cache_file=False,
        )

    def _get_individual_trl_datasets(
        self,
        datasets: list[tuple[str, str | None, str, bool]],
        batch_size: int,
        limit_batches_per_dataset: int | None,
    ) -> list[Dataset]:
        dataset_list = []
        for hf_dataset_id, subset, hf_split, __ in tqdm(datasets, desc="Loading individual datasets"):
            individual_dataset_paths = get_individual_dataset_paths(
                self.data_location,
                hf_dataset_id,
                subset,
                hf_split,
                self.tokenizer.name,
                batch_size,
            )
            dataset = try_to_load_dataset(
                individual_dataset_paths["trl"],
                hf_split,
                f"TRL {hf_dataset_id}",
            )
            if not dataset:
                raise ValueError(
                    f"Failed to load TRL dataset {hf_dataset_id} with subset {subset} and split {hf_split}. "
                    "Make sure to prepare all individual datasets in TRL mode first."
                )
            dataset = dataset.shuffle(seed=self.cfg.seed)
            if limit_batches_per_dataset is not None and limit_batches_per_dataset > 0:
                dataset = dataset.select(
                    range(
                        min(
                            limit_batches_per_dataset,
                            len(dataset),
                        )
                    )
                )
            dataset = self._apply_trl_mode(dataset)
            if self.cfg.trl_mode == "all":
                # If we take all templates we need to shuffle after splitting tempaltes to avoid having all of them clsutered
                dataset = dataset.shuffle(seed=self.cfg.seed)
            dataset_list.append(dataset)
        return dataset_list

    def _apply_trl_mode(self, dataset: Dataset) -> Dataset:
        if self.cfg.trl_mode == "single":

            def filter_func(batch):
                prompts, completions = [], []
                for messages in batch["messages"]:
                    prompts.append(messages[0]["prompt"])
                    completions.append(messages[0]["completion"])
                return {"prompt": prompts, "completion": completions}

        elif self.cfg.trl_mode == "all":

            def filter_func(batch):
                prompts = []
                completions = []
                for messages in batch["messages"]:
                    for message in messages:
                        prompts.append(message["prompt"])
                        completions.append(message["completion"])
                return {"prompt": prompts, "completion": completions}

        else:
            raise ValueError(f"Invalid trl_mode: {self.cfg.trl_mode}. Must be one of 'single' or 'all'.")

        return dataset.map(
            filter_func,
            batched=True,
            num_proc=self.cfg.preprocessing_workers,
            desc=f"Applying TRL mode {self.cfg.trl_mode}",
            remove_columns=dataset.column_names,
            load_from_cache_file=False,
        )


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
