import json
import math
import os
import sys
from typing import Any

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from scripts.get_datasets_statistics import collect_dataset_stats
from src.train.models import merge_model_config


def _normalized_log_metric(values: list[int]) -> list[float]:
    transformed = [math.log1p(value) for value in values]
    min_value = min(transformed)
    max_value = max(transformed)

    if math.isclose(min_value, max_value):
        return [1.0 for _ in transformed]

    return [(value - min_value) / (max_value - min_value) for value in transformed]


def rank_good_datasets(
    records: list[dict[str, Any]],
    top_k: int = 10,
    min_samples: int = 2,
    templates_weight: float = 0.8,
    samples_weight: float = 0.2,
) -> list[dict[str, Any]]:
    if templates_weight < 0 or samples_weight < 0:
        raise ValueError("templates_weight and samples_weight must be non-negative")

    weight_sum = templates_weight + samples_weight
    if math.isclose(weight_sum, 0.0):
        raise ValueError("At least one weight must be > 0")

    filtered_records = [
        record
        for record in records
        if isinstance(record.get("num_templates"), int)
        and isinstance(record.get("num_samples"), int)
        and int(record["num_templates"]) > 0
        and int(record["num_samples"]) >= min_samples
    ]

    if not filtered_records:
        return []

    templates_values = [int(record["num_templates"]) for record in filtered_records]
    samples_values = [int(record["num_samples"]) for record in filtered_records]

    templates_scores = _normalized_log_metric(templates_values)
    samples_scores = _normalized_log_metric(samples_values)

    normalized_templates_weight = templates_weight / weight_sum
    normalized_samples_weight = samples_weight / weight_sum

    ranked_records: list[dict[str, Any]] = []
    for record, templates_score, samples_score in zip(
        filtered_records, templates_scores, samples_scores
    ):
        final_score = (
            normalized_templates_weight * templates_score
            + normalized_samples_weight * samples_score
        )
        ranked_records.append(
            {
                "dataset_id": record["dataset_id"],
                "subset": record["subset"],
                "hf_split": record["hf_split"],
                "configured_split": record["configured_split"],
                "num_templates": int(record["num_templates"]),
                "num_samples": int(record["num_samples"]),
                "score": round(final_score, 6),
            }
        )

    ranked_records.sort(
        key=lambda record: (
            record["score"],
            record["num_templates"],
            record["num_samples"],
        ),
        reverse=True,
    )
    return ranked_records[:top_k]


def find_good_datasets(cfg: DictConfig) -> None:
    top_k = int(cfg.get("good_dataset_top_k", 10))
    min_samples = int(cfg.get("good_dataset_min_samples", 2))
    templates_weight = float(cfg.get("good_dataset_templates_weight", 0.8))
    samples_weight = float(cfg.get("good_dataset_samples_weight", 0.2))

    all_records: list[dict[str, Any]] = []
    for split in cfg.splits:
        all_records.extend(collect_dataset_stats(cfg, split))

    selected_datasets = rank_good_datasets(
        all_records,
        top_k=top_k,
        min_samples=min_samples,
        templates_weight=templates_weight,
        samples_weight=samples_weight,
    )

    output_dir = os.path.join(cfg.project_dir, "data", "analysis")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "good_datasets_topk.json")

    payload = {
        "selection_config": {
            "top_k": top_k,
            "min_samples": min_samples,
            "templates_weight": templates_weight,
            "samples_weight": samples_weight,
        },
        "num_candidates_before_filtering": len(all_records),
        "num_selected": len(selected_datasets),
        "selected_datasets": selected_datasets,
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    logger.info(f"Saved selected datasets to {output_path}")
    for idx, dataset in enumerate(selected_datasets, start=1):
        logger.info(
            f"#{idx} | {dataset['dataset_id']} | subset={dataset['subset']} | "
            f"split={dataset['hf_split']} | templates={dataset['num_templates']} | "
            f"samples={dataset['num_samples']} | score={dataset['score']:.4f}"
        )


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    assert cfg.get("model_name") is not None, (
        "model_name must be specified in the config to merge model-specific configurations."
    )

    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="SelectGoodDatasets", cfg=cfg)
    find_good_datasets(cfg)


if __name__ == "__main__":
    sys.exit(recipe_main())  # type: ignore
