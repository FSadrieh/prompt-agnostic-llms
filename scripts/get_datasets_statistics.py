import os
import sys
from typing import Any

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config
from tqdm import tqdm

from src.data.dataset_definition import DATASETS
from src.data.utils import get_individual_dataset_paths, read_properties
from src.train.models import merge_model_config


def get_batch_sizes(cfg: DictConfig) -> dict[str, int]:
    return {
        "train": int(cfg.train_batch_size),
        "validation": int(cfg.val_batch_size),
        "test": int(cfg.test_batch_size),
    }


def collect_dataset_stats(cfg: DictConfig, split: str, limit: int) -> list[dict[str, Any]]:
    batch_sizes = get_batch_sizes(cfg)
    data_args = {
        "batch_size": batch_sizes[split],
        "limit": limit,
        "template_mode": cfg.template_mode,
        "batch_mode": cfg.batch_mode,
    }
    tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
    data_location = os.path.join(cfg.project_dir, "data")
    records: list[dict[str, Any]] = []

    for hf_dataset_id, subset, hf_split, _is_old_dataset in tqdm(
        DATASETS[cfg.individual_dataset_list][split], desc=f"Collecting stats for {split}"
    ):
        properties_path = get_individual_dataset_paths(
            data_location, hf_dataset_id, subset, hf_split, tokenizer_name, data_args=data_args
        )

        try:
            properties = read_properties(properties_path["properties"])
        except FileNotFoundError:
            logger.warning(
                f"No properties file found for dataset {hf_dataset_id} with subset"
                f" {subset} and split {hf_split} at {properties_path['properties']}. Skipping."
            )
            continue

        try:
            num_templates = int(properties["raw"]["num_templates"])
            num_samples = int(properties["raw"]["num_samples"])
            num_majority_templates = int(properties["raw"].get("num_majority_templates", 0))
        except KeyError:
            logger.warning(
                f"No properties found for dataset {hf_dataset_id} with subset {subset} and split {hf_split}. Skipping."
            )
            continue

        records.append(
            {
                "dataset_id": hf_dataset_id,
                "subset": subset,
                "hf_split": hf_split,
                "num_templates": num_templates,
                "num_majority_templates": num_majority_templates,
                "num_samples": num_samples,
            }
        )

    return records


def print_split_table(split: str, records: list[dict[str, Any]]) -> None:
    col_name = "Dataset (id / subset / split)"
    col_samples = "Samples"
    col_templates = "Templates"
    col_majority = "Majority"

    rows = []
    for r in records:
        name = f"{r['dataset_id']} / {r['subset']} / {r['hf_split']}"
        rows.append(
            (
                name,
                r["num_samples"],
                r["num_templates"],
                r["num_majority_templates"],
            )
        )

    name_w = max([len(col_name)] + [len(row[0]) for row in rows])
    samples_w = max([len(col_samples)] + [len(f"{row[1]:,}") for row in rows])
    templates_w = max([len(col_templates)] + [len(f"{row[2]:,}") for row in rows])
    majority_w = max([len(col_majority)] + [len(f"{row[3]:,}") for row in rows])

    sep = f"+{'-' * (name_w + 2)}+{'-' * (samples_w + 2)}+{'-' * (templates_w + 2)}+{'-' * (majority_w + 2)}+"
    header = (
        f"| {col_name:<{name_w}} | {col_samples:>{samples_w}} | {col_templates:>{templates_w}}"
        f" | {col_majority:>{majority_w}} |"
    )

    print(f"\n{'=' * len(sep)}")
    print(f"  Split: {split}  ({len(records)} datasets)")
    print("=" * len(sep))
    print(sep)
    print(header)
    print(sep)
    for name, samples, templates, majority in rows:
        print(f"| {name:<{name_w}} | {samples:>{samples_w},} | {templates:>{templates_w},}" f" | {majority:>{majority_w},} |")
    print(sep)

    total_samples = sum(r["num_samples"] for r in records)
    min_templates = min(r["num_templates"] for r in records) if records else 0
    min_majority = min(r["num_majority_templates"] for r in records) if records else 0
    print(
        f"| {'MIN':<{name_w}} | {total_samples:>{samples_w},} | {min_templates:>{templates_w},}"
        f" | {min_majority:>{majority_w},} |"
    )
    print(sep)


def find_notable_datasets(cfg: DictConfig) -> None:
    limit_samples_per_dataset_split = {
        "train": cfg.limit_samples_per_dataset_split[0],
        "validation": cfg.limit_samples_per_dataset_split[1],
        "test": cfg.limit_samples_per_dataset_split[2],
    }

    for split in cfg.splits:
        limit = limit_samples_per_dataset_split.get(split, None)
        records = collect_dataset_stats(cfg, split, limit)
        print_split_table(split, records)


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    assert (
        cfg.get("model_name") is not None
    ), "model_name must be specified in the config to merge model-specific configurations."

    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    find_notable_datasets(cfg)


if __name__ == "__main__":
    sys.exit(recipe_main())  # type: ignore
