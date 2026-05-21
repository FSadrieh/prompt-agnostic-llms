import time

from datasets import Dataset
from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.data.batch_data import Batcher
from src.data.dataset_definition import TEST_REMOVED_TEMPLATES, VAL_REMOVED_TEMPLATES
from src.data.download_data import get_dataset
from src.data.tokenizer import BaseTokenizer, get_tokenizer, tokenize_dataset
from src.data.utils import (
    apply_template_mode,
    check_done,
    filter_tokenized_templates,
    get_individual_dataset_paths,
    read_properties,
    write_properties,
)
from src.train.models import merge_model_config


def prepare_dataset(
    dataset: Dataset,
    data_args: dict,
    individual_dataset_paths: dict,
    hf_dataset_id: str,
    subset: str | None,
    split: str,
    preprocessing_workers: int,
) -> tuple[Dataset, int]:
    properties = read_properties(individual_dataset_paths["properties"])
    num_majority_templates = int(properties["raw"]["num_majority_templates"])
    num_templates = int(properties["raw"]["num_templates"])
    if num_templates - num_majority_templates < 1 and data_args["template_mode"] == "other":
        raise ValueError(
            f"The dataset ({hf_dataset_id};{subset}) has only {num_templates - num_majority_templates} "
            "other templates. You cannot use template_mode 'other' for this dataset."
        )
    # Filter annotated bad/off-task templates by UUID.
    # Single mode is already filtered at tokenized level (before unpack); only apply here for batched mode.
    if data_args["filter_templates"]:
        removed_uuids = (
            TEST_REMOVED_TEMPLATES.get((hf_dataset_id, subset), set())
            if split == "test"
            else VAL_REMOVED_TEMPLATES.get((hf_dataset_id, subset), set())
        )
        dataset = filter_tokenized_templates(dataset, removed_uuids, preprocessing_workers)
    # Filter the dataset based on the template_mode
    if data_args["template_mode"] != "all":
        dataset = apply_template_mode(dataset, num_majority_templates, data_args["template_mode"], preprocessing_workers)
    # As we do not want empty batches we cap the dataset at a number of templates divisible by the batch size
    capped_len = (len(dataset) // data_args["batch_size"]) * data_args["batch_size"]
    dataset = dataset.select(range(capped_len))
    return dataset, num_majority_templates


BATCH_MODES = [
    "all",
    "batched",
    "single_one",
    "single_all_random",
    "single_one_template_per_batch",
    "single_all_templates_per_batch",
    "coin",
]


def _get_all_mode_batched_paths(
    data_location: str,
    tokenizer_name: str,
    hf_dataset_id: str,
    subset: str | None,
    hf_split: str,
    data_args: dict,
) -> dict[str, str]:
    """Return output batched paths for all concrete modes implied by batch_mode='all'."""
    batched_paths = {}
    for batch_mode in BATCH_MODES:
        if batch_mode == "all":
            continue
        mode_data_args = data_args.copy()
        mode_data_args["batch_mode"] = batch_mode
        if batch_mode == "coin":
            mode_data_args["template_mode"] = "majority"
        batched_paths[batch_mode] = get_individual_dataset_paths(
            data_location=data_location,
            hf_dataset_id=hf_dataset_id,
            subset=subset,
            split=hf_split,
            tokenizer_name=tokenizer_name,
            data_args=mode_data_args,
        )["batched"]
    return batched_paths


def prepare(
    tokenizer: BaseTokenizer,
    batcher: Batcher,
    data_location: str,
    hf_dataset_id: str,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    overwrite: bool,
    preprocessing_workers: int,
    data_args: dict,
    split: str,
    save_intermediate: bool,
) -> Dataset | dict[str, Dataset]:
    if data_args["batch_mode"] == "all" and not overwrite:
        all_mode_batched_paths = _get_all_mode_batched_paths(
            data_location=data_location,
            tokenizer_name=tokenizer.name,
            hf_dataset_id=hf_dataset_id,
            subset=subset,
            hf_split=hf_split,
            data_args=data_args,
        )
        if all(check_done(path) for path in all_mode_batched_paths.values()):
            logger.info(
                f"Skipping {hf_dataset_id} subset={subset} split={hf_split} for batch_mode=all — all concrete batch modes already exist."
            )
            return {}

    individual_dataset_paths = get_individual_dataset_paths(
        data_location=data_location,
        hf_dataset_id=hf_dataset_id,
        subset=subset,
        split=hf_split,
        tokenizer_name=tokenizer.name,
        data_args=data_args,
    )

    dataset, templates, majority_template_count, already_batched, already_tokenized = get_dataset(
        individual_dataset_paths=individual_dataset_paths,
        hf_dataset_id=hf_dataset_id,
        subset=subset,
        hf_split=hf_split,
        is_old_dataset=is_old_dataset,
        overwrite=overwrite,
        seed=batcher.seed,
        data_args=data_args,
        save_intermediate=save_intermediate,
    )
    if dataset is None:
        raise ValueError(f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}.")

    if already_batched:
        logger.info(f"Loaded batched {hf_dataset_id} dataset from disk. It has {len(dataset)} batches.")
        return dataset

    if already_tokenized:
        logger.info(f"Loaded tokenized {hf_dataset_id} dataset from disk. It has {len(dataset)} samples.")
        tokenized_dataset = dataset
        del dataset
    else:
        raw_dataset = dataset
        del dataset
        if templates is None or majority_template_count is None:
            raise ValueError(
                "Templates and majority template count must be provided if the dataset is not already tokenized. "
                f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}."
            )
        write_properties(
            individual_dataset_paths["properties"],
            {
                "raw": {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_samples": len(raw_dataset),
                    "num_templates": len(templates),
                    "num_majority_templates": majority_template_count,
                }
            },
            overwrite=True,
        )

        tokenized_dataset = tokenize_dataset(
            tokenizer,
            raw_dataset,
            templates,
            hf_dataset_id,
            subset,
            individual_dataset_paths,
            preprocessing_workers,
            hf_split=hf_split,
            save_intermediate=save_intermediate,
        )

    prepared_dataset, num_majority_templates = prepare_dataset(
        tokenized_dataset, data_args, individual_dataset_paths, hf_dataset_id, subset, split, preprocessing_workers
    )

    if data_args["batch_mode"] == "all":
        # Pre-compute coin's majority-filtered dataset before the loop so that
        # filter_tokenized_templates (num_proc=16) is not called mid-loop when the
        # process has accumulated file handles / memory from prior iterations.
        coin_data_args = {**data_args, "template_mode": "majority"}
        coin_prepared_dataset, _ = prepare_dataset(
            tokenized_dataset, coin_data_args, individual_dataset_paths, hf_dataset_id, subset, split, preprocessing_workers
        )

        for batch_mode in BATCH_MODES:
            new_data_args = data_args.copy()
            if batch_mode == "all":
                continue
            if batch_mode == "coin":
                new_data_args["template_mode"] = "majority"
            new_data_args["batch_mode"] = batch_mode
            mode_dataset_paths = get_individual_dataset_paths(
                data_location=data_location,
                hf_dataset_id=hf_dataset_id,
                subset=subset,
                split=hf_split,
                tokenizer_name=tokenizer.name,
                data_args=new_data_args,
            )
            if check_done(mode_dataset_paths["batched"]):
                logger.info(f"Skipping {batch_mode} — already processed at {mode_dataset_paths['batched']}.")
                continue
            batcher.batch_data(
                coin_prepared_dataset if batch_mode == "coin" else prepared_dataset,
                mode_dataset_paths,
                split,
                new_data_args,
                num_majority_templates,
            )

        return {}

    return batcher.batch_data(prepared_dataset, individual_dataset_paths, split, data_args, num_majority_templates)


@config.parse
def run(cfg: DictConfig) -> None:
    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    tokenizer = get_tokenizer(cfg.tokenizer)
    batcher = Batcher(
        tokenizer,
        cfg.preprocessing_workers,
        cfg.seed,
    )
    subset = cfg.subset
    if isinstance(subset, str) and subset.lower() in {"none", "null"}:
        subset = None
    if isinstance(subset, int):
        subset = str(subset)
    prepare(
        tokenizer=tokenizer,
        batcher=batcher,
        data_location=cfg.data_location,
        hf_dataset_id=cfg.hf_dataset_id,
        subset=subset,
        hf_split=cfg.hf_split,
        is_old_dataset=cfg.is_old_dataset,
        overwrite=cfg.overwrite,
        preprocessing_workers=cfg.preprocessing_workers,
        data_args={
            "batch_size": cfg.batch_size,
            "limit": cfg.limit,
            "template_mode": cfg.template_mode,
            "filter_templates": cfg.filter_templates,
            "batch_mode": cfg.batch_mode,
        },
        split=cfg.split,
        save_intermediate=cfg.save_intermediate,
    )


if __name__ == "__main__":
    run()
