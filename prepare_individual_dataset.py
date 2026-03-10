from print_on_steroids import logger
from torchtune import config
from omegaconf import DictConfig
from datasets import Dataset

from src.data.download_data import get_dataset
from src.data.utils import get_individual_dataset_paths, log_done, write_properties
from src.data.tokenize_data import Tokenizer
from src.data.batch_data import Batcher
from src.train.models import merge_model_config


def prepare(
    tokenizer_helper: Tokenizer,
    batcher: Batcher,
    data_location: str,
    hf_dataset_id: str,
    tokenizer_name: str,
    is_training: bool,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    batch_size: int,
    template_mode: str,
) -> Dataset:
    individual_dataset_paths = get_individual_dataset_paths(
        data_location,
        hf_dataset_id,
        subset,
        hf_split,
        tokenizer_name,
        batch_size,
        template_mode,
    )

    dataset, templates, majority_template_count, already_batched, already_tokenized = (
        get_dataset(
            individual_dataset_paths,
            hf_dataset_id,
            subset,
            hf_split,
            is_old_dataset,
        )
    )
    if not (dataset and templates and majority_template_count):
        raise ValueError(
            f"Failed to load dataset {hf_dataset_id} with subset {subset} and split {hf_split}."
        )
    if already_batched:
        logger.info(f"Loaded batched {hf_dataset_id} dataset from disk.")
        log_done(individual_dataset_paths["batched"])
        return dataset

    if already_tokenized:
        logger.info(f"Loaded tokenized {hf_dataset_id} dataset from disk.")
    else:
        write_properties("raw", dataset, individual_dataset_paths["dataset_properties"])
        tokenized_dataset = tokenizer_helper.tokenize_data(
            dataset,
            templates,
            hf_dataset_id,
            subset,
            individual_dataset_paths["tokenized"],
        )
        write_properties(
            "tokenized",
            tokenized_dataset,
            individual_dataset_paths["dataset_properties"],
        )

    batched_dataset = batcher.batch_data(
        tokenized_dataset,
        individual_dataset_paths["batched"],
        batch_size,
        is_training,
        majority_template_count,
        template_mode,
    )
    write_properties(
        "batched",
        batched_dataset,
        individual_dataset_paths["dataset_properties"],
        batch_size,
    )
    return batched_dataset


@config.parse
def run(cfg: DictConfig) -> None:
    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    tokenizer = config.instantiate(cfg.tokenizer)
    tokenizer_helper = Tokenizer(
        tokenizer,
        cfg.preprocessing_workers,
    )
    batcher = Batcher(
        tokenizer,
        cfg.preprocessing_workers,
        cfg.seed,
    )
    subset = cfg.subset
    if isinstance(subset, str) and subset.lower() in {"none", "null"}:
        subset = None
    return prepare(
        tokenizer_helper,
        batcher,
        cfg.data_location,
        cfg.hf_dataset_id,
        cfg.tokenizer_name,
        cfg.is_training,
        subset,
        cfg.hf_split,
        cfg.is_old_dataset,
        cfg.batch_size,
        cfg.template_mode,
    )


if __name__ == "__main__":
    run()
