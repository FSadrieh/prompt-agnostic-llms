import os
import subprocess
import sys
import time

from datasets import Dataset, concatenate_datasets
from dotenv import load_dotenv
from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config
from tqdm import tqdm

from src.data.batch_data import Batcher
from src.data.dataset_definition import DATASETS
from src.data.tokenize_data import Tokenizer
from src.data.utils import (
    check_error,
    get_processed_dataset_path,
    log_done,
    try_to_load_dataset,
    check_done,
    get_individual_dataset_paths,
    read_properties,
)
from prepare_individual_dataset import prepare
from src.train.models import merge_model_config
from src.train.utils import wait_for_debugger

load_dotenv()


class DataPreparer:
    """Prepares the dataset by tokenizing and preprocessing it.

    Note: This class works on the our dataset level, thus combining multiple datasets into one."""

    def __init__(self, cfg: DictConfig):
        if cfg.debug:
            wait_for_debugger(True)

        self.should_prepare_individual_datasets = cfg.should_prepare_individual_datasets

        ### Shared data args
        self.batch_sizes = {
            "train": cfg.train_batch_size,
            "validation": cfg.batch_size_val,
            "test": cfg.batch_size_test,
        }
        self.seed = cfg.seed
        self.data_location = os.path.join(cfg.project_dir, "data")
        self.preprocessing_workers = cfg.preprocessing_workers
        self.tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        self.hf_home = os.path.join(cfg.project_dir, ".cache", "hf_home")
        self.hf_datasets_cache = os.path.join(self.hf_home, "datasets")
        self.hf_hub_cache = os.path.join(self.hf_home, "hub")
        self.transformers_cache = os.path.join(self.hf_home, "transformers")

        ### Individual dataset args
        self.model_name = cfg.model_name
        tokenizer = config.instantiate(cfg.tokenizer)
        tokenizer.pad_id = tokenizer.eos_id
        self.tokenize_helper = Tokenizer(
            tokenizer,
            self.preprocessing_workers,
        )
        self.batcher = Batcher(
            tokenizer,
            self.preprocessing_workers,
            self.seed,
        )
        # TODO: Maybe we could also have this for the other mode?
        self.only_get_status = cfg.get("only_get_status", False)
        self.launch_sbatch = cfg.launch_sbatch

        ### Merged dataset args
        self.dataset_name = cfg.dataset_name
        if cfg.dataset_name in ["raw", "tokenized", "batched"]:
            raise ValueError(
                "dataset_name cannot be 'raw', 'tokenized', or 'batched'. Please specify a valid dataset name."
            )
        self.individual_dataset_list = cfg.individual_dataset_list
        self.template_mode = cfg.template_mode

        # TODO: Filter options like limit_batches_per_dataset are currently not implemented.
        self.limit_batches_per_dataset = cfg.limit_batches_per_dataset

    def prepare_data(self, split: str):
        """Prepares the data for the given split by tokenizing and preprocessing it."""

        if self.should_prepare_individual_datasets or self.only_get_status:
            # We prepare the underlying individual datasets
            self.prepare_individual_datasets(split)
            return

        # Merge the datasets in some new way (e.g. concatenate and shuffle) and save the merged dataset to disk
        processed_data_path = get_processed_dataset_path(
            self.data_location,
            self.dataset_name,
            self.tokenizer_name,
            split,
            self.batch_sizes[split],
        )

        # Check if the data is already processed
        if try_to_load_dataset(processed_data_path, split, "Processed") is not None:
            logger.info(
                f"Processed dataset for split={split} already exists. Skipping preparation."
            )
            return

        # Here we can insert more filtering for now we only concatenate
        prepared_dataset = concatenate_datasets(
            self._get_individual_datasets(
                DATASETS[self.individual_dataset_list][split], self.batch_sizes[split]
            )
        )

        prepared_dataset = prepared_dataset.shuffle(seed=self.seed)
        # Save the processed dataset
        prepared_dataset.save_to_disk(
            processed_data_path, num_proc=self.preprocessing_workers
        )
        log_done(processed_data_path)
        logger.info(f"Saved {split} dataset to {processed_data_path}")

    def prepare_individual_datasets(self, split: str):
        """Handles individual datasets by tokenizing and saving them to disk."""
        # We always prepare all datasets (DATASET["all"]) all other dataset in dataset_definitions.py are subset of this one
        unfinished_datasets = self._get_individual_unfinished_dataset_names(
            DATASETS["all"][split], split
        )
        if self.only_get_status:
            return

        if self.launch_sbatch and unfinished_datasets:
            logger.info("Launching sbatch jobs for individual dataset preparation.")
            self._submit_dataset_array_jobs(split, unfinished_datasets)

            while unfinished_datasets:
                time.sleep(60 * 5)  # Check every 5 minutes
                unfinished_datasets = self._get_individual_unfinished_dataset_names(
                    DATASETS["all"][split], split
                )

        # If we do not launch sbatch jobs we prepare all datasets sequentially to merge them
        else:
            for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(
                unfinished_datasets, desc="Iterating over datasets"
            ):
                prepare(
                    tokenizer_helper=self.tokenize_helper,
                    batcher=self.batcher,
                    data_location=self.data_location,
                    hf_dataset_id=hf_dataset_id,
                    tokenizer_name=self.tokenizer_name,
                    is_training=bool(split == "train"),
                    subset=subset,
                    hf_split=hf_split,
                    is_old_dataset=is_old_dataset,
                    batch_size=self.batch_sizes[split],
                )

        logger.info("All individual datasets are prepared.")

    def _get_individual_unfinished_dataset_names(
        self, datasets: list[tuple[str, str | None, str, bool]], split: str
    ) -> list[tuple[str, str | None, str, bool]]:
        unfinished_datasets = []
        for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(
            datasets, desc="Iterating over datasets"
        ):
            batched_dataset_path = get_individual_dataset_paths(
                self.data_location,
                hf_dataset_id,
                subset,
                hf_split,
                self.tokenizer_name,
                self.batch_sizes[split],
            )["batched"]
            if not check_done(batched_dataset_path):
                unfinished_datasets.append(
                    (hf_dataset_id, subset, hf_split, is_old_dataset)
                )
                if self.only_get_status:
                    error = check_error(batched_dataset_path)
                    error = f"Error: {error}" if error else "No error log found."
                    logger.warning(
                        f"Unprepared: {hf_dataset_id} subset: {subset} split: {hf_split}. {error}"
                    )
        logger.info(
            f"Status check for split={split}: {len(datasets) - len(unfinished_datasets)}/{len(datasets)} datasets are prepared."
        )
        return unfinished_datasets

    def _submit_dataset_array_jobs(
        self, split: str, datasets: list[tuple[str, str | None, str, bool]]
    ) -> None:
        os.makedirs("unprepared_datasets", exist_ok=True)
        os.makedirs(self.hf_home, exist_ok=True)
        os.makedirs(self.hf_datasets_cache, exist_ok=True)
        os.makedirs(self.hf_hub_cache, exist_ok=True)
        os.makedirs(self.transformers_cache, exist_ok=True)

        todo_file = os.path.join(
            "unprepared_datasets", f"prepare_{self.dataset_name}_{split}.txt"
        )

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
            f"model_name={self.model_name} "
            f"data_location={self.data_location} "
            f"tokenizer_name={self.tokenizer_name} "
            f"is_training={bool(split == 'train')} "
            'hf_dataset_id="$HF_DATASET_ID" '
            "subset=$SUBSET "
            'hf_split="$HF_SPLIT" '
            "is_old_dataset=$IS_OLD_DATASET "
            f"batch_size={batch_size} "
            f"preprocessing_workers={self.preprocessing_workers} "
            f"seed={self.seed}"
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
            f"--output=slurm/output/prepare_datasets/%A_%a.out",
            f"--error=slurm/error/prepare_datasets/%A_%a.err",
            "--partition=cpu-batch",
            "--account=sci-demelo",
            "--nodes=1",
            f"--cpus-per-task={self.preprocessing_workers}",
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
        logger.info(
            f"Submitted sbatch array job for {len(datasets)} datasets in split={split}."
        )

    def _get_individual_datasets(
        self, datasets: list[tuple[str, str | None, str, bool]], batch_size: int
    ) -> list[Dataset]:
        dataset_list = []
        for hf_dataset_id, subset, hf_split, __ in tqdm(
            datasets, desc="Loading individual datasets"
        ):
            individual_dataset_paths = get_individual_dataset_paths(
                self.data_location,
                hf_dataset_id,
                subset,
                hf_split,
                self.tokenizer_name,
                batch_size,
            )
            try:
                properties = read_properties(individual_dataset_paths["properties"])
                num_majority_templates = int(
                    properties["raw"]["num_majority_templates"]
                )
                num_templates = int(properties["raw"]["num_templates"])
                if (
                    num_majority_templates < 2
                    or num_templates - num_majority_templates < 1
                ):
                    raise ValueError(
                        f"The templates of this dataset are wrong. It has {num_majority_templates} majority templates and {num_templates - num_majority_templates} other templates."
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
                    f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}. Make sure to prepare all individual datasets first. Error: {e}"
                ) from e
            # Filter the dataset based on the template_mode
            dataset = self._apply_template_mode(dataset, num_majority_templates)
            dataset_list.append(dataset)
        return dataset_list

    def _apply_template_mode(
        self, dataset: Dataset, num_majority_templates: int
    ) -> Dataset:
        if self.template_mode == "majority":
            filter_func = lambda x: {"batches": x["batches"][:num_majority_templates]}
        elif self.template_mode == "other":
            filter_func = lambda x: {"batches": x["batches"][num_majority_templates:]}
        elif self.template_mode == "all":
            filter_func = lambda x: {"batches": x["batches"]}
        else:
            raise ValueError(
                f"Invalid template_mode: {self.template_mode}. Must be one of 'majority', 'other' or 'all'."
            )

        return dataset.map(
            filter_func,
            batched=False,
            num_proc=self.preprocessing_workers,
            desc=f"Applying template mode {self.template_mode}",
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
