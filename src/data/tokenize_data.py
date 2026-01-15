import os
import subprocess
from typing import Optional, Tuple

import datasets
from datasets import Dataset, load_dataset
from print_on_steroids import logger
from promptsource.templates import DatasetTemplates, TemplateCollection
from torchtune.data import Message
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from src.data.dataset_definition import DATASETS
from src.data.utils import log_done, log_error


class Tokenizer:
    """Loads all datasets with the different templates and tokenizes them."""

    def __init__(
        self,
        tokenizer,
        tokenizer_name: str,
        data_location: str,
        seed,
        firstn_datasets: int,  # set for 0 when using all datasets
        only_tokenize_data: bool,
        tokenize_dataset: str | None,
        preprocessing_workers: int,
    ):
        self.tokenizer = tokenizer
        self.tokenizer_name = tokenizer_name
        self.data_location = data_location
        self.seed = seed
        self.firstn_datasets = firstn_datasets
        self.only_tokenize_data = only_tokenize_data
        self.tokenize_dataset = tokenize_dataset
        self.preprocessing_workers = preprocessing_workers

    def tokenize_all_datasets(
        self, split: str, data_mode: str, individual_tokenized_data_path: str
    ) -> Dataset:
        """Tokenizes all datasets specified in DATASETS.

        First tries to load a tokenized dataset from disk, if not found it loads the dataset from the hub and tokenizes it.
        Finally merges all datasets, shuffles them and saves them to disk. Main function called from outside.
        """
        dataset_list = []
        if self.tokenize_dataset:
            dataset_id, subset, dataset_split, is_old_dataset = (
                self.tokenize_dataset.split(";")
            )
            all_datasets: list[tuple[str, str | None, str, bool]] = [
                (
                    dataset_id,
                    subset if subset != "None" else None,
                    dataset_split,
                    is_old_dataset == "True",
                )
            ]
        else:
            all_datasets: list[tuple[str, str | None, str, bool]] = DATASETS[split]

        if self.firstn_datasets > 0:
            if self.tokenize_dataset:
                logger.warning(
                    "firstn_datasets is set but tokenize_dataset_id is not -1. Ignoring firstn_datasets."
                )
            else:
                all_datasets = all_datasets[: self.firstn_datasets]

        for dataset_id, subset, dataset_split, is_old_dataset in tqdm(
            all_datasets, desc="Iterating over datasets"
        ):
            templates = (
                DatasetTemplates(dataset_id)
                if not subset
                else DatasetTemplates(f"{dataset_id}/{subset}")
            )

            dataset_path = (
                os.path.join(individual_tokenized_data_path, dataset_id, subset)
                if subset
                else os.path.join(individual_tokenized_data_path, dataset_id)
            )
            already_tokenized, dataset = self._load_potentially_cached_dataset(
                dataset_id, subset, dataset_split, dataset_path, is_old_dataset
            )
            if not dataset:
                continue

            if already_tokenized:
                logger.info(f"Loaded {dataset_id} dataset from disk.")
                dataset_list.append(dataset)
            else:
                try:
                    dataset = self.tokenize_single_dataset(
                        dataset, templates, dataset_id, subset
                    )
                    dataset.save_to_disk(dataset_path)
                    log_done(dataset_path)
                    dataset_list.append(dataset)
                    logger.info(f"Tokenized and saved {dataset_id} dataset to disk.")

                except Exception as e:
                    os.makedirs(dataset_path, exist_ok=True)
                    logger.error(f"Error processing dataset {dataset_id}: {e}")
                    log_error(dataset_path, e)
                    continue

        if self.only_tokenize_data:
            return dataset_list[0]

        # We merge all datasets, shuffle them and save them to disk
        full_dataset = datasets.concatenate_datasets(dataset_list)
        del dataset_list
        if data_mode == "single_sample_batch":
            full_dataset = full_dataset.shuffle(seed=self.seed)

        return full_dataset

    def _load_potentially_cached_dataset(
        self,
        dataset_id: str,
        subset: str | None,
        split: str,
        dataset_path: str,
        is_old_dataset: bool,
    ) -> Tuple[bool, Optional[Dataset]]:
        """
        Try to load a dataset first from disk, then from the hub for old datasets loading from the hub may
        not work correctly. Thus we need to load it first with the old dataset version.
        """
        # We first try to load the dataset from disk if we have tokenized it before
        try:
            dataset = Dataset.load_from_disk(dataset_path)
            logger.info(f"Loaded {dataset_id} dataset from disk.")
            return True, dataset
        except (OSError, FileNotFoundError):
            # If this fails we try to load the dataset from the hub
            if dataset_id == "story_cloze":
                dataset = _handle_story_cloze(split)
            else:
                try:
                    dataset = load_dataset(dataset_id, subset, split=split)
                except Exception as e:
                    if is_old_dataset:
                        dataset = _load_old_dataset(dataset_id, subset, split)
                    else:
                        # If we do not have an old dataset then there is a real error in the first load attempt
                        raise e
            logger.info(f"Loaded {dataset_id} dataset from the hub.")
            return False, dataset

    def tokenize_single_dataset(
        self,
        dataset: Dataset,
        templates: TemplateCollection,
        dataset_id: str,
        subset: str | None,
    ) -> Dataset:
        """Tokenizes a dataset with the given templates.
        First finds templates with the same label. Then tokenizes the dataset with these templates.
        """
        majority_templates = self._find_majority_label(dataset, templates, dataset_id)
        if len(majority_templates) < 2:
            logger.warning(
                f"Only {len(majority_templates)} templates found for dataset {dataset_id}. Skipping dataset."
            )
            return None
        tokenize_function = make_tokenize_function(
            self.tokenizer, majority_templates, dataset_id, subset
        )
        return dataset.map(
            tokenize_function,
            num_proc=self.preprocessing_workers,
            batched=True,
            batch_size=1,
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset",
        )

    def _find_majority_label(
        self, dataset: Dataset, templates: TemplateCollection, dataset_id: str
    ) -> list[tuple[str, TemplateCollection]]:
        """Finds the templates that expects the majority label for a given sample. We check the first 100 samples.
        We work with the assumption that if the labels are the same for the first 100 samples they are the same for all samples
        """
        samples = dataset.select(range(min(100, len(dataset))))
        majority_templates = list(templates.templates.items())
        for sample in samples:
            if not majority_templates:
                return []
            templates_by_label = {}
            for template_id, template in majority_templates:
                try:
                    _, label = template.apply(sample)
                    # We want to make sure the selected label is not empty
                    if label is None or label == "":
                        continue
                    templates_by_label.setdefault(label, []).append(
                        (template_id, template)
                    )
                except Exception:
                    # If the template fails on the sample we skip it
                    continue
            if not templates_by_label:
                return []
            majority_label = max(
                templates_by_label, key=lambda k: len(templates_by_label[k])
            )
            majority_templates = templates_by_label[majority_label]

        logger.info(
            f"Selected {len(majority_templates)} of {len(templates.templates)} templates for dataset {dataset_id}."
        )
        # For logging purpose we return the first sample with a majority template applied
        majority_example = majority_templates[0][1].apply(samples[0])
        logger.info(
            f'A majority template gives: "{majority_example[0]}" -> "{majority_example[1]}"'
        )
        return majority_templates


def make_tokenize_function(
    tokenizer: PreTrainedTokenizerFast,
    good_templates: list[tuple[str, TemplateCollection]],
    dataset_id: str,
    subset: str | None,
):
    """Helper function to create a tokenize function for the dataset mapping."""

    def tokenize_function(sample: dict) -> dict:
        """Tokenizes a single sample with all good templates. This is where the actual tokenization happens."""
        # As we use batched mapping we get a list of samples with one element
        sample = {k: v[0] if isinstance(v, list) else v for k, v in sample.items()}
        example_tokens, example_prompt, template_ids = [], [], []
        for template_id, template in good_templates:
            tokens, label = template.apply(sample)
            messages = [
                Message(role="user", content=tokens, masked=True),
                Message(role="assistant", content="", masked=True),
            ]
            example_prompt.append(
                tokenizer({"messages": messages}, inference=True)["tokens"]
            )
            messages[1] = Message(role="assistant", content=label)
            example_tokens.append(
                tokenizer({"messages": messages}, inference=False)["tokens"]
            )
            template_ids.append(template_id)

        template_ids = [
            dataset_id + (f"_{subset}_" if subset else "_") + t for t in template_ids
        ]
        # As we use batched mapping we need to return lists of the tokenized examples
        return {
            "tokens": [example_tokens],
            "prompt": [example_prompt],
            "templates": [template_ids],
        }

    return tokenize_function


### Helpers ###


def _load_old_dataset(dataset_id: str, subset: str | None, split: str) -> Dataset:
    """Loads the dataset with the old version of datasets."""
    # Old datasets need to be downloaded once into the cache with an older version of datasets
    # Then we can load them with the current version. If the normal load_dataset fails we try this workaround.
    logger.info(f"Loading old dataset {dataset_id} before processing.")
    command = [
        "uv",
        "run",
        "--no-project",
        "--isolated",
        "--with",
        "datasets==3.6.0",
        "python",
        "-c",
        f"from datasets import load_dataset; load_dataset('{dataset_id}', {f"'{subset}'" if subset else None}, trust_remote_code=True)",
    ]
    # Pass through HuggingFace cache environment variables to avoid filling /tmp
    env = os.environ.copy()
    env.setdefault("TMPDIR", env.get("HF_HOME", "/tmp"))
    logger.info(f"Using TMPDIR={env['TMPDIR']} for old dataset loading.")

    try:
        subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to load old dataset {dataset_id}. Error:\n{e.stderr}")
        raise e
    return load_dataset(dataset_id, subset, split=split)


def _handle_story_cloze(split: str) -> Dataset:
    dataset = load_dataset(
        "csv",
        data_files={
            "test": "data/cloze_test_test__spring2016 - cloze_test_ALL_test.csv"
        },
    )[split]
    return dataset.rename_columns(
        {
            "InputSentence1": "input_sentence_1",
            "InputSentence2": "input_sentence_2",
            "InputSentence3": "input_sentence_3",
            "InputSentence4": "input_sentence_4",
            "RandomFifthSentenceQuiz1": "sentence_quiz1",
            "RandomFifthSentenceQuiz2": "sentence_quiz2",
            "AnswerRightEnding": "answer_right_ending",
        }
    )
