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
from src.data.utils import get_individual_dataset_paths, try_to_load_dataset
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
    top_k: int,
    min_samples: int,
    templates_weight: float,
    samples_weight: float,
    min_other_templates: int,
) -> list[dict[str, Any]]:
    assert templates_weight + samples_weight == 1.0, (
        "The sum of templates_weight and samples_weight must be 1.0."
    )
    filtered_records = [
        record
        for record in records
        if record["num_samples"] >= min_samples
        and record["num_templates"] - record["num_majority_templates"]
        >= min_other_templates
    ]

    if not filtered_records:
        return []

    majority_templates_values = [
        int(record["num_majority_templates"]) for record in filtered_records
    ]
    samples_values = [int(record["num_samples"]) for record in filtered_records]

    majority_templates_scores = _normalized_log_metric(majority_templates_values)
    samples_scores = _normalized_log_metric(samples_values)

    ranked_records: list[dict[str, Any]] = []
    for record, majority_templates_score, samples_score in zip(
        filtered_records, majority_templates_scores, samples_scores
    ):
        final_score = (
            templates_weight * majority_templates_score + samples_weight * samples_score
        )
        ranked_records.append(
            {
                "dataset_id": record["dataset_id"],
                "subset": record["subset"],
                "hf_split": record["hf_split"],
                "configured_split": record["configured_split"],
                "num_templates": int(record["num_templates"]),
                "num_majority_templates": int(record["num_majority_templates"]),
                "num_samples": int(record["num_samples"]),
                "score": round(final_score, 6),
            }
        )

    ranked_records.sort(
        key=lambda record: (
            record["score"],
            record["num_majority_templates"],
            record["num_samples"],
        ),
        reverse=True,
    )
    return ranked_records[:top_k]


def _decode_with_truncation(tokenizer: Any, token_ids: list[int]) -> str:
    eos_id = getattr(tokenizer, "eos_id", None)
    eot_id = getattr(tokenizer, "eot_id", None)

    if eos_id is not None and eos_id in token_ids:
        token_ids = token_ids[: token_ids.index(eos_id)]
    elif eot_id is not None and eot_id in token_ids:
        token_ids = token_ids[: token_ids.index(eot_id)]

    return tokenizer.decode(token_ids)


def _detokenize_template_examples(
    tokenized_dataset: Any,
    tokenizer: Any,
    max_examples: int,
) -> list[dict[str, Any]]:
    num_examples = min(max_examples, len(tokenized_dataset))
    preview: list[dict[str, Any]] = []

    for example_idx in range(num_examples):
        row = tokenized_dataset[example_idx]
        template_rows: list[dict[str, Any]] = []

        for template_id, prompt_ids, token_ids in zip(
            row["templates"], row["prompt"], row["tokens"]
        ):
            prompt_ids = [int(token_id) for token_id in prompt_ids]
            token_ids = [int(token_id) for token_id in token_ids]
            answer_ids = (
                token_ids[len(prompt_ids) :]
                if len(token_ids) >= len(prompt_ids)
                else []
            )

            template_rows.append(
                {
                    "template_id": template_id,
                    "prompt_text": _decode_with_truncation(tokenizer, prompt_ids),
                    "full_text": _decode_with_truncation(tokenizer, token_ids),
                    "answer_text": _decode_with_truncation(tokenizer, answer_ids),
                }
            )

        preview.append(
            {
                "example_index": example_idx,
                "num_templates": len(template_rows),
                "templates": template_rows,
            }
        )

    return preview


def add_tokenized_preview_examples(
    cfg: DictConfig,
    selected_datasets: list[dict[str, Any]],
) -> None:
    if not selected_datasets:
        return

    batch_sizes = {
        "train": int(cfg.train_batch_size),
        "validation": int(cfg.batch_size_val),
        "test": int(cfg.batch_size_test),
    }
    tokenizer = config.instantiate(cfg.tokenizer)
    tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
    data_location = os.path.join(cfg.project_dir, "data")
    max_examples = int(cfg.get("good_dataset_preview_examples", 3))

    for dataset in selected_datasets:
        configured_split = dataset["configured_split"]
        paths = get_individual_dataset_paths(
            data_location=data_location,
            hf_dataset_id=dataset["dataset_id"],
            subset=dataset["subset"],
            split=dataset["hf_split"],
            tokenizer_name=tokenizer_name,
            batch_size=batch_sizes[configured_split],
        )

        tokenized_dataset = try_to_load_dataset(
            paths["tokenized"],
            dataset["hf_split"],
            f"Tokenized {dataset['dataset_id']}",
        )
        if tokenized_dataset is None:
            dataset["tokenized_preview_examples"] = []
            dataset["tokenized_preview_error"] = (
                f"Tokenized dataset not found at {paths['tokenized']}"
            )
            continue

        dataset["tokenized_preview_examples"] = _detokenize_template_examples(
            tokenized_dataset=tokenized_dataset,
            tokenizer=tokenizer,
            max_examples=max_examples,
        )


def find_good_datasets(cfg: DictConfig) -> None:
    top_k = int(cfg.get("good_dataset_top_k", 10))
    min_samples = int(cfg.get("good_dataset_min_samples", 20_000))
    templates_weight = float(cfg.get("good_dataset_templates_weight", 0.8))
    samples_weight = float(cfg.get("good_dataset_samples_weight", 0.2))
    min_other_templates = int(cfg.get("good_dataset_min_other_templates", 2))

    all_records: list[dict[str, Any]] = []
    for split in cfg.splits:
        all_records.extend(collect_dataset_stats(cfg, split))

    selected_datasets = rank_good_datasets(
        all_records,
        top_k=top_k,
        min_samples=min_samples,
        templates_weight=templates_weight,
        samples_weight=samples_weight,
        min_other_templates=min_other_templates,
    )
    add_tokenized_preview_examples(cfg, selected_datasets)

    output_dir = os.path.join(cfg.project_dir, "data", "analysis")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "good_datasets_topk.json")

    payload = {
        "selection_config": {
            "top_k": top_k,
            "min_samples": min_samples,
            "templates_weight": templates_weight,
            "samples_weight": samples_weight,
            "min_other_templates": min_other_templates,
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
            f"split={dataset['hf_split']} | majority_templates={dataset['num_majority_templates']} | "
            f"templates={dataset['num_templates']} | "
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
