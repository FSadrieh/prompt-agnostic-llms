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
from src.data.dataset_definition import DATASETS, TEST_REMOVED_TEMPLATES, VAL_REMOVED_TEMPLATES
from src.data.tokenizer import get_tokenizer
from src.data.trl import get_individual_trl_datasets
from src.data.utils import (
    apply_template_filter,
    apply_template_mode,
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
        self.limit_samples_per_dataset_split = {
            "train": cfg.limit_samples_per_dataset_split[0],
            "validation": cfg.limit_samples_per_dataset_split[1],
            "overlapping_val": cfg.limit_samples_per_dataset_split[2],
            "test": cfg.limit_samples_per_dataset_split[3],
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
        self.get_status = cfg.get("get_status", False)

        ### Merged dataset args
        if cfg.dataset_name in ["raw", "tokenized", "batched"]:
            raise ValueError("dataset_name cannot be 'raw', 'tokenized', or 'batched'. Please specify a valid dataset name.")

        if cfg.coin_mode and cfg.trl_mode is not None:
            raise ValueError("coin_mode and trl_mode cannot be used together. Please choose one of them.")

        if cfg.coin_mode and (cfg.template_mode != "majority" or cfg.train_batch_size % 4 != 0):
            raise ValueError(
                "coin_mode requires template_mode to be 'majority' and train_batch_size to be divisible by 4."
                f"Found template_mode={cfg.template_mode} and train_batch_size={cfg.train_batch_size}."
            )

    def prepare_data(self, split: str):
        """Prepares the data for the given split by tokenizing and preprocessing it."""

        if (self.cfg.coin_mode or self.cfg.single_mode is not None) and split != "train":
            logger.warning("CoIN and single mode is only applied to the training split.")
            return

        if self.cfg.prepare or self.get_status:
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
            self.cfg.coin_mode,
            self.cfg.single_mode,
            self.cfg.trl_mode,
            self.cfg.get("filter_templates", False),
        )

        # Check if the data is already processed
        if try_to_load_dataset(processed_data_path, split, "Processed") is not None and not self.cfg.override:
            logger.info(f"Processed dataset for split={split} already exists. Skipping preparation.")
            return

        # Here we can insert more filtering for now we only concatenate
        if self.cfg.trl_mode is not None:
            prepared_dataset = concatenate_datasets(
                get_individual_trl_datasets(
                    DATASETS[self.cfg.individual_dataset_list][split],
                    self.batch_sizes[split],
                    self.data_location,
                    self.cfg.trl_mode,
                    self.tokenizer.name,
                    self.cfg.seed,
                    self.cfg.preprocessing_workers,
                    self.limit_samples_per_dataset_split[split],
                )
            )
        else:
            prepared_dataset = concatenate_datasets(
                self._get_individual_datasets(
                    DATASETS[self.cfg.individual_dataset_list][split],
                    self.batch_sizes[split],
                    split,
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
        if self.get_status:
            return
        if self.cfg.override:
            logger.warning("Overriding already prepared datasets. This is usually not what you want!")
            unfinished_datasets = DATASETS["all"][split]

        if self.cfg.launch_sbatch and unfinished_datasets:
            logger.info("Launching sbatch jobs for individual dataset preparation.")
            self._submit_dataset_array_jobs(split, unfinished_datasets)
            return

        # If we do not launch sbatch jobs we prepare all datasets sequentially to merge them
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
                override=self.cfg.override,
                trl_mode=self.cfg.trl_mode,
                coin_mode=self.cfg.coin_mode,
                preprocessing_workers=self.cfg.preprocessing_workers,
                single_mode=self.cfg.single_mode,
                limit=self.limit_samples_per_dataset_split[split],
                filter_templates=self.cfg.get("filter_templates", False),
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
                self.limit_samples_per_dataset_split[split],
                self.cfg.single_mode,
            )
            if self.cfg.trl_mode is not None:
                dataset_path = dataset_paths["trl"]
            elif self.cfg.coin_mode and split == "train":
                dataset_path = dataset_paths["coin"]
            elif self.cfg.single_mode is not None and split == "train":
                dataset_path = dataset_paths["single_filtered" if self.cfg.get("filter_templates", False) else "single"]
            else:
                dataset_path = dataset_paths["batched"]
            if not check_done(dataset_path):
                if self.cfg.coin_mode and split == "train":
                    try:
                        error = check_error(dataset_paths["coin"])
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
                if self.cfg.get("get_status", False):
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
            f"override={self.cfg.override} "
            f"coin_mode={self.cfg.coin_mode} "
            f"limit={self.limit_samples_per_dataset_split[split]} "
            f"single_mode={self.cfg.single_mode}"
        )
        # Due to the null/None confusion
        if self.cfg.trl_mode is not None:
            wrap_cmd += f" trl_mode={self.cfg.trl_mode}"
        if self.cfg.get("filter_templates", False):
            wrap_cmd += " filter_templates=True"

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

    def _get_individual_datasets(
        self,
        datasets: list[tuple[str, str | None, str, bool]],
        batch_size: int,
        split: str,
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
                self.limit_samples_per_dataset_split[split],
                self.cfg.single_mode,
            )
            try:
                properties = read_properties(individual_dataset_paths["properties"])
                num_majority_templates = int(properties["raw"]["num_majority_templates"])
                num_templates = int(properties["raw"]["num_templates"])
                if num_templates - num_majority_templates < 1 and self.cfg.template_mode == "other":
                    raise ValueError(
                        f"The dataset ({hf_dataset_id};{subset};{hf_split}) has only {num_templates - num_majority_templates} "
                        "other templates. You cannot use template_mode 'other' for this dataset."
                    )
                if self.cfg.coin_mode and split == "train":
                    path = individual_dataset_paths["coin"]
                elif self.cfg.single_mode is not None and split == "train":
                    path = individual_dataset_paths["single_filtered" if self.cfg.get("filter_templates", False) else "single"]
                else:
                    path = individual_dataset_paths["batched"]
                dataset = try_to_load_dataset(
                    path,
                    hf_split,
                    f"Batched {hf_dataset_id}",
                )
                if not dataset:
                    raise ValueError("Batched dataset not found.")
            except Exception as e:
                # We expect some datasets to fail for the coin dataset if they do not have enough majority templates
                if self.cfg.coin_mode and split == "train":
                    try:
                        error = check_error(individual_dataset_paths["coin"])
                        if error and "num_majority_templates must be at least 3 for CoIN training, but got" in error["error"]:
                            logger.warning(
                                f"Skipping {hf_dataset_id} subset: {subset} split: {hf_split} for CoIN dataset. {error}"
                            )
                            continue
                    except Exception as e_inner:
                        logger.error(
                            f"Failed to check error log for {hf_dataset_id} subset: {subset} split: {hf_split}: {e_inner}"
                        )
                raise ValueError(
                    f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}. "
                    "Make sure to prepare all individual datasets first."
                ) from e
            # Filter annotated bad/off-task templates by UUID.
            # Single mode is already filtered at tokenized level (before unpack); only apply here for batched mode.
            is_single = self.cfg.single_mode is not None and split == "train"
            if self.cfg.get("filter_templates", False) and not is_single:
                removed_uuids = (
                    TEST_REMOVED_TEMPLATES.get((hf_dataset_id, subset), set())
                    if split == "test"
                    else VAL_REMOVED_TEMPLATES.get((hf_dataset_id, subset), set())
                )
                dataset = apply_template_filter(dataset, removed_uuids, self.cfg.preprocessing_workers)
            # Filter the dataset based on the template_mode
            if self.cfg.template_mode != "all" and split == "train" and not self.cfg.coin_mode:
                dataset = apply_template_mode(
                    dataset, num_majority_templates, self.cfg.template_mode, self.cfg.preprocessing_workers
                )
            dataset_list.append(dataset)
        return dataset_list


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
