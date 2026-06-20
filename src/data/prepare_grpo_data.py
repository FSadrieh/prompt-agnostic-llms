"""Prepares plain-text prompt/answer datasets for GRPO training (grpo.py).

Unlike prepare_data.py, this pipeline is tokenizer-independent: each promptsource template is
rendered to a prompt string and a gold answer string (no tokenization, no batching). Only
datasets with at least `grpo.num_templates` templates (after UUID filtering) are kept; the
first `grpo.num_templates` templates (majority templates first) are used. Rows are stored
example-major: the rows of one example are consecutive, ordered by template_idx, which
grpo.py's all_in_one_batch mode relies on for building advantage groups.

Requires promptsource, so run in the tune env (not trl):
    python src/data/prepare_grpo_data.py dataset_name=master-thesis
"""

import json
import os
import time

from datasets import Dataset, concatenate_datasets
from omegaconf import OmegaConf
from print_on_steroids import logger
from promptsource.templates import TemplateCollection
from tqdm import tqdm

from src.data.dataset_definition import DATASETS, TEST_REMOVED_TEMPLATES, VAL_REMOVED_TEMPLATES
from src.data.download_data import load_raw_dataset
from src.data.utils import check_done, get_grpo_dataset_path, log_done

SPLIT_LIMIT_IDX = {"train": 0, "validation": 1, "test": 2}

OUTPUT_COLUMNS = ["prompt", "gold_answer", "dataset", "template", "template_idx", "example_id"]


def make_render_function(templates: list[tuple[str, TemplateCollection]], dataset_id: str):
    """Renders one example with all templates into `len(templates)` rows (example-major).

    Examples that any template fails to render are dropped entirely, so every kept example
    contributes exactly len(templates) consecutive rows.
    """

    def render(sample: dict) -> dict:
        # As we use batched mapping with batch_size=1 each value is a list with one element
        sample = {k: v[0] if isinstance(v, list) else v for k, v in sample.items()}
        prompts, answers = [], []
        for _, template in templates:
            try:
                applied = template.apply(sample)
            except Exception:
                applied = None
            if not applied or len(applied) != 2 or not str(applied[0]).strip() or not str(applied[1]).strip():
                return {column: [] for column in OUTPUT_COLUMNS}
            prompts.append(str(applied[0]))
            answers.append(str(applied[1]))
        num_templates = len(templates)
        return {
            "prompt": prompts,
            "gold_answer": answers,
            "dataset": [dataset_id] * num_templates,
            "template": [template_id for template_id, _ in templates],
            "template_idx": list(range(num_templates)),
            "example_id": [sample["example_id"]] * num_templates,
        }

    return render


def render_dataset(
    data_location: str,
    hf_dataset_id: str,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    split: str,
    limit: int | None,
    num_templates: int,
    seed: int,
    preprocessing_workers: int,
) -> tuple[Dataset | None, dict]:
    """Renders one HuggingFace dataset to prompt/answer rows, or None if it has too few templates."""
    dataset_id = f"{hf_dataset_id}_{subset}" if subset else hf_dataset_id
    raw_dataset_path = os.path.join(
        data_location,
        "individual_datasets",
        hf_dataset_id,
        subset if subset else "default",
        hf_split,
        str(limit) if limit else "full",
        "raw",
    )
    removed_uuids = (TEST_REMOVED_TEMPLATES if split == "test" else VAL_REMOVED_TEMPLATES).get((hf_dataset_id, subset), set())
    raw_dataset, templates, majority_template_count, _, _ = load_raw_dataset(
        raw_dataset_path, hf_dataset_id, subset, hf_split, is_old_dataset, seed, limit, removed_uuids, split == "test"
    )
    if len(templates) < num_templates or majority_template_count < num_templates:
        logger.warning(
            f"Skipping {dataset_id} ({split}): only {majority_template_count} majority templates need {num_templates}."
        )
        return None, {"dataset": dataset_id, "num_templates": len(templates)}
    templates = templates[:num_templates]

    if "example_id" in raw_dataset.column_names:
        raw_dataset = raw_dataset.remove_columns("example_id")
    raw_dataset = raw_dataset.add_column("example_id", list(range(len(raw_dataset))))
    rendered = raw_dataset.map(
        make_render_function(templates, dataset_id),
        batched=True,
        batch_size=1,
        num_proc=preprocessing_workers,
        remove_columns=raw_dataset.column_names,
        desc=f"Rendering {dataset_id}",
        load_from_cache_file=False,
    )
    info = {
        "dataset": dataset_id,
        "examples": len(rendered) // num_templates,
        "rows": len(rendered),
        "skipped_examples": len(raw_dataset) - len(rendered) // num_templates,
        "num_majority_templates": majority_template_count,
        "templates": [template_id for template_id, _ in templates],
    }
    if info["skipped_examples"]:
        logger.warning(f"{dataset_id} ({split}): dropped {info['skipped_examples']} examples a template could not render.")
    return rendered, info


def main() -> None:
    cfg = OmegaConf.merge(
        OmegaConf.load("cfgs/base_grpo_config.yaml"),
        OmegaConf.from_cli(),
    )
    data_location = cfg.get("data_dir") or os.path.join(cfg.project_dir, "data")
    num_templates = cfg.grpo.num_templates
    preprocessing_workers = cfg.get("preprocessing_workers", 8)

    for split in cfg.get("splits", ["train", "validation"]):
        limit = cfg.limit_samples_per_dataset_split[SPLIT_LIMIT_IDX[split]]
        output_path = get_grpo_dataset_path(data_location, cfg.dataset_name, split, limit, num_templates)
        if check_done(output_path) and not cfg.get("overwrite", False):
            logger.info(f"GRPO {split} dataset already exists at {output_path}. Skipping.")
            continue

        rendered_datasets, properties, skipped_datasets = [], {}, []
        for hf_dataset_id, subset, hf_split, is_old_dataset in tqdm(DATASETS["all"][split], desc=f"Rendering {split}"):
            dataset, info = render_dataset(
                data_location=data_location,
                hf_dataset_id=hf_dataset_id,
                subset=subset,
                hf_split=hf_split,
                is_old_dataset=is_old_dataset,
                split=split,
                limit=limit,
                num_templates=num_templates,
                seed=cfg.seed,
                preprocessing_workers=preprocessing_workers,
            )
            if dataset is None:
                skipped_datasets.append(info)
                continue
            rendered_datasets.append(dataset)
            properties[info.pop("dataset")] = info

        if not rendered_datasets:
            raise RuntimeError(f"No GRPO datasets rendered for split '{split}' (all were skipped).")
        merged = concatenate_datasets(rendered_datasets)
        merged.save_to_disk(output_path, num_proc=preprocessing_workers)
        with open(os.path.join(output_path, "properties.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_templates": num_templates,
                    "rows": len(merged),
                    "datasets": properties,
                    "skipped_datasets": skipped_datasets,
                },
                f,
                indent=2,
            )
        log_done(output_path)
        logger.info(f"Saved GRPO {split} dataset ({len(merged)} rows, {len(properties)} datasets) to {output_path}.")


if __name__ == "__main__":
    main()
