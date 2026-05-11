import json
import math
import os
import sys
from typing import Any, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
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


def get_split_limit_batches(cfg: DictConfig, split_index: int, split: str) -> Optional[int]:
    limits = cfg.get("limit_samples_per_dataset_split")
    if limits is None:
        return None

    try:
        raw_limit = limits[split_index]
    except (IndexError, TypeError):
        logger.warning(f"No limit_samples_per_dataset_split value configured for split {split}.")
        return None

    if raw_limit is None:
        return None

    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        logger.warning(f"Invalid limit_samples_per_dataset_split value {raw_limit} for split {split}.")
        return None

    if limit <= 0:
        return None

    return limit


def collect_dataset_stats(cfg: DictConfig, split: str, split_index: int) -> list[dict[str, Any]]:
    batch_sizes = get_batch_sizes(cfg)
    tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
    data_location = os.path.join(cfg.project_dir, "data")
    limit = get_split_limit_batches(cfg, split_index, split)

    records: list[dict[str, Any]] = []

    for hf_dataset_id, subset, hf_split, _is_old_dataset in tqdm(
        DATASETS[cfg.individual_dataset_list][split], desc=f"Collecting stats for {split}"
    ):
        properties_path = get_individual_dataset_paths(
            data_location,
            hf_dataset_id,
            subset,
            hf_split,
            tokenizer_name,
            batch_sizes[split],
            limit,
            single_mode=cfg.single_mode,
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
            num_majority_templates = int(properties["raw"]["num_majority_templates"])
            num_batches = int(properties["batched"][str(batch_sizes[split])]["num_batches"])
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
                "configured_split": split,
                "num_templates": num_templates,
                "num_samples": num_samples,
                "num_majority_templates": num_majority_templates,
                "num_batches": num_batches,
            }
        )

    return records


def get_top_bottom_datasets(
    records: list[dict[str, Any]],
    metric_key: str,
    k: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    metric_records = [record for record in records if isinstance(record.get(metric_key), int)]
    sorted_records = sorted(metric_records, key=lambda record: int(record[metric_key]))

    def to_summary_entry(record: dict[str, Any], key: str) -> dict[str, Any]:
        return {
            "dataset_id": record["dataset_id"],
            "subset": record["subset"],
            "hf_split": record["hf_split"],
            "configured_split": record["configured_split"],
            key: record[key],
        }

    return {
        f"min_{k}": [to_summary_entry(record, metric_key) for record in sorted_records[:k]],
        f"max_{k}": [to_summary_entry(record, metric_key) for record in sorted_records[-k:][::-1]],
    }


def plot_histogram(values: list[int], title: str, xlabel: str, output_path: str) -> None:
    if not values:
        logger.warning(f"No values available for '{title}'. Skipping plot.")
        return

    plt.figure(figsize=(10, 6))
    plt.hist(values, bins="auto", edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of datasets")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_histogram_exponential_bins(
    values: list[int],
    title: str,
    xlabel: str,
    output_path: str,
    bins_per_power_of_two: int = 3,
    limit_value: Optional[int] = None,
) -> None:
    if not values:
        logger.warning(f"No values available for '{title}'. Skipping plot.")
        return

    positive_values = [value for value in values if value > 0]
    if not positive_values:
        logger.warning(f"No positive values available for '{title}'. Skipping plot.")
        return

    min_value = min(positive_values)
    max_value = max(positive_values)
    min_exp = math.floor(math.log2(min_value))
    max_exp = math.ceil(math.log2(max_value))
    n_bins = max(1, (max_exp - min_exp) * bins_per_power_of_two)
    ratio = 2 ** (1 / bins_per_power_of_two)

    bin_edges = [2**min_exp]
    for _ in range(n_bins):
        bin_edges.append(bin_edges[-1] * ratio)
    if bin_edges[-1] < max_value:
        bin_edges.append(max_value)

    plt.figure(figsize=(10, 6))
    plt.hist(positive_values, bins=bin_edges, edgecolor="black")
    if limit_value is not None and limit_value > 0:
        plt.axvline(
            limit_value,
            color="red",
            linestyle="-",
            linewidth=2,
            label=f"Limit: {limit_value}",
        )
        plt.legend()
    plt.xscale("log", base=2)
    axis = plt.gca().xaxis
    axis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{int(value):,}" if value >= 1 else f"{value:g}"))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of datasets exponential bins")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def find_notable_datasets(cfg: DictConfig) -> None:
    all_records: list[dict[str, Any]] = []
    split_records_map: dict[str, list[dict[str, Any]]] = {}
    batch_sizes = get_batch_sizes(cfg)

    for split_index, split in enumerate(cfg.splits):
        split_records = collect_dataset_stats(cfg, split, split_index)
        split_records_map[split] = split_records
        all_records.extend(split_records)

    num_templates_all = [int(record["num_templates"]) for record in all_records]
    num_majority_templates_all = [int(record["num_majority_templates"]) for record in all_records]
    num_samples_all = [int(record["num_samples"]) for record in all_records]

    output_dir = os.path.join(cfg.project_dir, "data", "analysis")
    os.makedirs(output_dir, exist_ok=True)

    num_templates_hist_path = os.path.join(output_dir, "hist_num_templates.png")
    num_majority_templates_hist_path = os.path.join(output_dir, "hist_num_majority_templates.png")
    num_samples_hist_path = os.path.join(output_dir, "hist_num_samples.png")
    summary_path = os.path.join(output_dir, "histogram_summary.json")

    plot_histogram(
        num_templates_all,
        "Histogram of num_templates over all datasets",
        "num_templates",
        num_templates_hist_path,
    )
    plot_histogram(
        num_majority_templates_all,
        "Histogram of num_majority_templates over all datasets",
        "num_majority_templates",
        num_majority_templates_hist_path,
    )
    plot_histogram_exponential_bins(
        num_samples_all,
        "Histogram of num_samples over all datasets (exponential bins)",
        "num_samples",
        num_samples_hist_path,
    )

    num_batches_hist_paths: dict[str, str] = {}
    for split_index, split in enumerate(cfg.splits):
        split_records = split_records_map.get(split, [])
        num_batches_split = [int(record["num_batches"]) for record in split_records]
        split_batch_size = batch_sizes[split]
        split_limit = get_split_limit_batches(cfg, split_index, split)

        split_hist_path = os.path.join(output_dir, f"hist_num_batches_{split}.png")
        num_batches_hist_paths[split] = split_hist_path

        plot_histogram_exponential_bins(
            num_batches_split,
            f"Histogram of num_batches for {split} split (batch_size={split_batch_size}, exponential bins)",
            "num_batches",
            split_hist_path,
            limit_value=split_limit,
        )

    summary = {
        "num_datasets_with_num_templates": len(num_templates_all),
        "num_datasets_with_num_samples": len(num_samples_all),
        "num_templates": {
            "min": min(num_templates_all) if num_templates_all else None,
            "max": max(num_templates_all) if num_templates_all else None,
            **get_top_bottom_datasets(all_records, "num_templates", k=3),
        },
        "num_majority_templates": {
            "min": (min(num_majority_templates_all) if num_majority_templates_all else None),
            "max": (max(num_majority_templates_all) if num_majority_templates_all else None),
            **get_top_bottom_datasets(all_records, "num_majority_templates", k=3),
        },
        "num_samples": {
            "min": min(num_samples_all) if num_samples_all else None,
            "max": max(num_samples_all) if num_samples_all else None,
            **get_top_bottom_datasets(all_records, "num_samples", k=3),
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved num_templates histogram to {num_templates_hist_path}")
    logger.info(f"Saved num_majority_templates histogram to {num_majority_templates_hist_path}")
    logger.info(f"Saved num_samples histogram to {num_samples_hist_path}")
    for split, split_hist_path in num_batches_hist_paths.items():
        logger.info(f"Saved num_batches histogram for {split} split to {split_hist_path}")
    logger.info(f"Saved histogram summary to {summary_path}")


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
    find_notable_datasets(cfg)


if __name__ == "__main__":
    sys.exit(recipe_main())  # type: ignore
