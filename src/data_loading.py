import os
import subprocess
from typing import Optional, Tuple

import datasets
import torch
from datasets import Dataset, load_dataset, load_from_disk
from print_on_steroids import logger
from promptsource.templates import DatasetTemplates, TemplateCollection
from torchtune.data import Message
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from src.dataset_definition import DATASETS
from src.sanity_check_classes import (
    validate_single_sample_batch,
    validate_single_template_batches,
)


class CustomDataLoader:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        tokenizer_name: str,
        train_data_mode: str,
        batch_size: int,
        firstn_datasets: int,  # set for 0 when using all datasets
        seed: int,
        data_location: str,
        preprocessing_workers: int,
        val_batch_size: int,
        test_batch_size: int,
        only_tokenize_data: bool,
        tokenize_dataset_id: int,
        sanity_check_dataloading: bool = False,
    ):
        super().__init__()

        self.tokenizer = tokenizer
        self.tokenizer_name = tokenizer_name.replace("/", "_")
        self.train_data_mode = train_data_mode
        # To keep the validation comparable we always use single template batches for validation and testing
        self.eval_data_mode = "single_template_batches"
        self.data_mode = None

        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size
        self.firstn_datasets = firstn_datasets
        self.data_location = data_location
        self.preprocessing_workers = preprocessing_workers
        self.only_tokenize_data = only_tokenize_data
        self.tokenize_dataset_id = tokenize_dataset_id
        self.seed = seed

        self.loader: Optional[PromptLoader] = None

        self.sanity_check_dataloading = sanity_check_dataloading

    def get_dataset(self, split: str) -> None:
        self.data_mode = (
            self.train_data_mode if split == "train" else self.eval_data_mode
        )
        try:
            dataset = load_from_disk(self.processed_data_path(split))
            logger.info("Data already prepared, skipping preparation.")
        except Exception:
            self.loader = PromptLoader(
                self.tokenizer,
                self.seed,
                self.tokenized_data_path(),
                self.data_mode,
                self.firstn_datasets,
                self.only_tokenize_data,
                self.tokenize_dataset_id,
                self.preprocessing_workers,
            )
            dataset = self.preprocess_data(split)
            logger.info("Data not prepared, preparing data.")
        return dataset

    def tokenized_data_path(self) -> str:
        """Creates the path for the tokenized data"""
        assert self.data_mode is not None, (
            "Data mode is not set. Please load a dataset first."
        )
        return f"{self.data_location}/tokenized_{self.tokenizer_name}_{self.data_mode}_{self.firstn_datasets}"

    def processed_data_path(self, split: str) -> str:
        assert self.data_mode is not None, (
            "Data mode is not set. Please load a dataset first."
        )
        base_path = f"{self.data_location}/processed_{self.tokenizer_name}_{self.data_mode}_{self.firstn_datasets}"
        batch_size = self._get_batch_size(split)
        return os.path.join(f"{base_path}_{batch_size}", split)

    def preprocess_data(self, split: str) -> Dataset:
        if not os.path.isdir(self.processed_data_path(split)):
            os.makedirs(self.processed_data_path(split), exist_ok=True)

        try:
            dataset = Dataset.load_from_disk(self.tokenized_data_path() + f"/{split}/")
        except OSError:
            logger.info(f"Creating tokenized dataset for {split}...")
            dataset = self.loader.tokenize_datasets(split=split)

        if self.only_tokenize_data:
            return dataset

        batch_size = self._get_batch_size(split)

        dataset = dataset.map(
            make_preprocess_function(batch_size, self.tokenizer, self.data_mode),
            batched=True,
            batch_size=1_000,
            remove_columns=dataset.column_names,
            num_proc=self.preprocessing_workers,
            desc="Preprocessing dataset",
        )
        if self.data_mode == "single_template_batches":
            dataset = dataset.shuffle(seed=self.seed)

        dataset.save_to_disk(self.processed_data_path(split))

        logger.info(f"Saved {split} dataset to {self.processed_data_path(split)}")
        return dataset

    def _get_batch_size(self, split: str) -> int:
        if split == "train":
            return self.batch_size
        elif split == "validation":
            return self.val_batch_size
        return self.test_batch_size

    def get_collator(self, split: str):
        def _collate(
            batch: dict[str, list[list[int | str]]],
        ) -> dict[str, torch.Tensor | list[str]]:
            templates: list[str] = batch.pop("templates")
            collated_batch: dict[str, torch.Tensor | list[str]] = {
                k: torch.tensor(v) for k, v in batch.items()
            }
            collated_batch["templates"] = templates
            return collated_batch

        def collate_for_single_sample_batch(
            examples: list[dict[str, dict[str, list[list[int | str]]]]],
        ) -> dict[str, torch.Tensor | list[str]]:
            batch = _collate(examples[0]["batches"])
            if self.sanity_check_dataloading:
                validate_single_sample_batch(batch, self._get_batch_size(split))
            return batch

        def collate_for_single_template_batches(
            examples: tuple[dict[str, list[dict[str, list[list[int | str]]]]]],
        ) -> list[dict[str, torch.Tensor | str]]:
            collated_batch = []
            for example in examples[0]["batches"]:
                collated_batch.append(_collate(example))
            if self.sanity_check_dataloading:
                validate_single_template_batches(
                    collated_batch, self._get_batch_size(split)
                )
            return collated_batch

        data_mode = self.data_mode if split == "train" else self.eval_data_mode
        return (
            collate_for_single_sample_batch
            if data_mode == "single_sample_batch"
            else collate_for_single_template_batches
        )


def make_preprocess_function(
    batch_size: int, tokenizer: PreTrainedTokenizerFast, data_mode: str
):
    """
    Return the preprocessing function for the dataset.
    As input we have a tokenized lists for each sample (a sample is one general question answer pair). The list contain varying amount of examples (a sample is a concrete prompt for a question answer pair).
    We want to batch the model input guaranteeing that all examples from a sample are in the same batch.
    Therefore, we greedily fill the batch until all examples from the next sample would not fit.
    For training we need the input_ids containing the prompt, the label, the eos token and maybe right padding; the labels (same size as the input_ids), but containing a -100 everywhere except for the label part;
    the attention mask is 1 everywhere for padding; and the sample count (how many examples for each sample are in the batch).
    For generation we need left padded input_ids, the raw labels and the attention mask.
    """

    def padding_helper(
        to_pad: list[torch.tensor], pad_right=True, pad_id: int = tokenizer.pad_id
    ) -> torch.tensor:
        max_len = max(len(t) for t in to_pad)
        if pad_right:
            padded = [
                torch.nn.functional.pad(t, (0, max_len - t.shape[0]), value=pad_id)
                for t in to_pad
            ]
        else:
            padded = [
                torch.nn.functional.pad(t, (max_len - t.shape[0], 0), value=pad_id)
                for t in to_pad
            ]
        return torch.stack(padded)

    def make_generation_label(
        example_tokens: torch.tensor, example_prompt: torch.tensor
    ) -> torch.tensor:
        generation_label = example_tokens[
            len(example_prompt) :
        ]  # The label for the generation is the original label

        # We do not want the model to generate end_of_text
        return generation_label[:-1]

    def _flush_batch(
        batch_tokens: list[torch.tensor],
        batch_prompt: list[torch.tensor],
        batch_generation_label: list[torch.tensor],
        batch_templates: list[str],
        batch_counter: list[int] = None,
    ) -> dict:
        """
        Takes all lists and makes one batch out of them. Converts the lists to tensors and pads them.
        """
        # We find the maximum length in the batch and pad the input
        tokens = padding_helper(
            batch_tokens,
            pad_right=True,
            pad_id=tokenizer.special_tokens["<|finetune_right_pad_id|>"],
        )
        prompt = padding_helper(batch_prompt, pad_right=False)
        generation_label = padding_helper(batch_generation_label, pad_right=True)
        # Shift the tokens to the right by one position
        labels = torch.cat(
            [
                tokens[:, 1:],
                torch.full(
                    (tokens.size(0), 1),
                    fill_value=-100,
                    dtype=tokens.dtype,
                    device=tokens.device,
                ),
            ],
            dim=-1,
        )

        labels[labels == tokenizer.special_tokens["<|finetune_right_pad_id|>"]] = -100
        labels[labels == tokenizer.eos_id] = -100

        batch = {
            "tokens": tokens.long(),
            "labels": labels.long(),
            "prompt": prompt.long(),
            "generation_label": generation_label.long(),
            "templates": batch_templates,
        }
        if batch_counter:
            batch["sample_count"] = batch_counter
        return batch

    def single_sample_batch_preprocess_function(examples):
        """
        Goal: Keep all paraphrasings of one sample together in the same batch.
        The input examples are lists of the tokens, prompts and templates for each sample (That means each sample gets one list with all examples for this sample).
        The goal for single_sample_batch preprocessing is to ensure that in each batch we have all examples for a given sample.
        We do this by greedily filling the batch until the next sample would not fit.
        Mixing datasets in a batch is ensured, by having the examples shuffled, prior to this function.
        """
        batches = []
        batch_tokens = []
        batch_generation_label = []
        batch_prompt = []
        batch_counter = []
        batch_templates = []

        for sample_tokens, sample_prompt, sample_templates in zip(
            examples["tokens"],
            examples["prompt"],
            examples["templates"],
        ):
            # If we have more examples for a give input than micro batch size we can not leave them in one batch
            if len(sample_tokens) > batch_size:
                raise ValueError(
                    f"Examples per sample {len(sample_tokens)} is greater than micro batch size {batch_size}."
                )

            # If the examples of the next sample would not fit in the batch we create a new batch
            if len(batch_tokens) + len(sample_tokens) > batch_size:
                batches.append(
                    _flush_batch(
                        batch_tokens=batch_tokens,
                        batch_prompt=batch_prompt,
                        batch_generation_label=batch_generation_label,
                        batch_templates=batch_templates,
                        batch_counter=batch_counter,
                    )
                )
                # Reset everything for the next batch
                batch_tokens = []
                batch_prompt = []
                batch_generation_label = []
                batch_counter = []
                batch_templates = []

            for example_tokens, example_prompt in zip(sample_tokens, sample_prompt):
                batch_tokens.append(torch.tensor(example_tokens))
                batch_prompt.append(torch.tensor(example_prompt))
                batch_generation_label.append(
                    torch.tensor(make_generation_label(example_tokens, example_prompt))
                )

            # For each samples we append how many examples it has
            batch_counter.append(len(sample_tokens))
            batch_templates.extend(sample_templates)

        return {"batches": batches}

    def single_template_batches_preprocess_function(examples):
        """
        Goal: Keep all examples of one template together, and organize batches so that all templates of a dataset appear within one optimizer step across multiple gradient-accumulation steps.

        The input examples are lists of the tokens, prompts and templates for each sample (That means each sample gets one list with all examples for this sample).
        The goal of the single template batch approach is:
        1. Each template has its own batch
        2. All templates of a dataset are in one optimizer step
        3. Different datasets are in one optimizer step

        Therefore, we create single template batches, which are lists of batches (of the specified batch size), where each batch contains the examples for one template.
        The single template batches ensures 1 and 2. To ensure 3 we shuffle the single template batches afterwards and need to set gradient accumulation steps to > 1.
        """
        # batches is a list of all single template batches
        batches = []
        # We want a batch per template. So single_template_batch needs to be the same length as the number of templates
        single_template_batches = [
            {"batch_tokens": [], "batch_prompt": [], "batch_generation_label": []}
            for _ in examples["templates"][0]
        ]
        start_of_batch_idx = 0
        for sample_idx, sample in enumerate(
            zip(
                examples["tokens"],
                examples["prompt"],
                examples["templates"],
            )
        ):
            sample_tokens, sample_prompt, sample_templates = sample

            # If the batch should be full we flush it
            # Note on dataset borders it does not need to be full
            if sample_idx % batch_size == 0 and sample_idx > 0:
                batches.append(
                    [
                        _flush_batch(
                            batch_tokens=single_template_batch["batch_tokens"],
                            batch_prompt=single_template_batch["batch_prompt"],
                            batch_generation_label=single_template_batch[
                                "batch_generation_label"
                            ],
                            batch_templates=[template_name]
                            * len(single_template_batch["batch_tokens"]),
                        )
                        # We match each single_sample_batch with its template_name
                        for single_template_batch, template_name in zip(
                            single_template_batches,
                            examples["templates"][start_of_batch_idx],
                        )
                    ]
                )
                # Reset the single template batch for the next sample
                start_of_batch_idx = sample_idx
                single_template_batches = [
                    {
                        "batch_tokens": [],
                        "batch_prompt": [],
                        "batch_generation_label": [],
                    }
                    for _ in examples["templates"][start_of_batch_idx]
                ]

            for example_idx, example in enumerate(
                zip(sample_tokens, sample_prompt, sample_templates)
            ):
                example_tokens, example_prompt, example_template = example
                # We make sure each batch has only one dataset. Thus we throw away the first examples of the next dataset and create a smaller batch
                if example_template not in examples["templates"][start_of_batch_idx]:
                    continue
                single_template_batches[example_idx]["batch_tokens"].append(
                    torch.tensor(example_tokens)
                )
                single_template_batches[example_idx]["batch_prompt"].append(
                    torch.tensor(example_prompt)
                )
                single_template_batches[example_idx]["batch_generation_label"].append(
                    torch.tensor(make_generation_label(example_tokens, example_prompt))
                )

        return {"batches": batches}

    if data_mode == "single_sample_batch":
        return single_sample_batch_preprocess_function
    if data_mode == "single_template_batches":
        return single_template_batches_preprocess_function
    raise ValueError(
        f"Unknown data mode {data_mode}. Please use 'single_sample_batch' or 'single_template_batches'."
    )


class PromptLoader:
    """Loads all datasets with the different templates and tokenizes them."""

    def __init__(
        self,
        tokenizer,
        seed,
        tokenized_data_path,
        data_mode: str,
        firstn_datasets: int,  # set for 0 when using all datasets
        only_tokenize_data: bool,
        tokenize_dataset_id: int,
        preprocessing_workers: int,
    ):
        self.firstn_datasets = firstn_datasets
        self.tokenizer = tokenizer
        self.seed = seed
        self.tokenized_data_path = tokenized_data_path
        self.data_mode = data_mode
        self.tokenize_dataset_id = tokenize_dataset_id
        self.only_tokenize_data = only_tokenize_data
        self.preprocessing_workers = preprocessing_workers

    def tokenize_datasets(self, split: str = "train") -> Dataset:
        """Tokenizes all datasets specified in DATASETS.

        First tries to load a tokenized dataset from disk, if not found it loads the dataset from the hub and tokenizes it.
        Finally merges all datasets, shuffles them and saves them to disk. Main function called from outside.
        """
        dataset_list = []
        all_datasets = (
            [DATASETS[split][self.tokenize_dataset_id]]
            if self.tokenize_dataset_id != -1
            else DATASETS[split]
        )
        for dataset_id, subset, dataset_split, is_old_dataset in tqdm(
            all_datasets, desc="Iterating over datasets"
        ):
            try:
                templates = (
                    DatasetTemplates(dataset_id)
                    if not subset
                    else DatasetTemplates(f"{dataset_id}/{subset}")
                )

                dataset_path = (
                    os.path.join(self.tokenized_data_path, dataset_id, subset)
                    if subset
                    else os.path.join(self.tokenized_data_path, dataset_id)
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
                    dataset = self.tokenize_dataset(
                        dataset, templates, dataset_id, subset
                    )
                    dataset.save_to_disk(dataset_path)
                    dataset_list.append(dataset)
            except Exception as e:
                logger.error(f"Error processing dataset {dataset_id}: {e}")
                continue

        if self.only_tokenize_data:
            return dataset_list[0]

        # We merge all datasets, shuffle them and save them to disk
        full_dataset = datasets.concatenate_datasets(dataset_list)
        del dataset_list
        if self.data_mode == "single_sample_batch":
            full_dataset = full_dataset.shuffle(seed=self.seed)
        full_dataset.save_to_disk(os.path.join(self.tokenized_data_path, split))
        return full_dataset

    def _load_potentially_cached_dataset(
        self,
        dataset_id: str,
        subset: str,
        split: str,
        dataset_path: str,
        is_old_dataset: bool,
    ) -> Tuple[bool, Optional[Dataset]]:
        """
        Try to load a dataset first from disk, then from the hub for old datasets loading from the hub may
        not work correctly. Thus we need to load it first with the old dataset version.
        """

        def _handle_story_cloze() -> Dataset:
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

        # We first try to load the dataset from disk if we have tokenized it before
        try:
            dataset = Dataset.load_from_disk(dataset_path)
            logger.info(f"Loaded {dataset_id} dataset from disk.")
            return True, dataset
        except OSError:
            # If this fails we try to load the dataset from the hub
            try:
                if dataset_id == "story_cloze":
                    dataset = _handle_story_cloze()
                else:
                    try:
                        dataset = load_dataset(dataset_id, subset, split=split)
                    except Exception as e:
                        if is_old_dataset:
                            # Old datasets need to be downloaded once into the cache with an older version of datasets
                            # Then we can load them with the current version. If the normal load_dataset fails we try this workaround.
                            logger.info(
                                f"Loading old dataset {dataset_id} before processing."
                            )
                            command = [
                                "uv",
                                "run",
                                "--no-project",
                                "--isolated",
                                "--with",
                                "datasets==3.6.0",
                                "python",
                                "-c",
                                f"from datasets import load_dataset; load_dataset('{dataset_id}', {subset if subset else None}, trust_remote_code=True)",
                            ]
                            subprocess.run(command, check=True)
                            dataset = load_dataset(dataset_id, subset, split=split)
                        else:
                            # If we do not have an old dataset then there is a real error in the first load attempt
                            raise e
            except Exception as e:
                print(f"Could not load dataset {dataset_id} due to {e}")
            print(f"Loaded {dataset_id} dataset from the hub.")
            return False, dataset

    def tokenize_dataset(
        self,
        dataset: Dataset,
        templates: TemplateCollection,
        dataset_id: str,
        subset: str,
    ) -> Dataset:
        """Tokenizes a dataset with the given templates.
        First finds templates with the same label. Then tokenizes the dataset with these templates.
        """
        majority_templates, majority_example = self._find_majority_label(
            dataset, templates
        )
        logger.info(
            f"Selected {len(majority_templates)} of {len(templates.templates)} templates for dataset {dataset_id}."
        )
        logger.info(
            f'A majority template gives: "{majority_example[0]}" -> "{majority_example[1]}"'
        )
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
        self, dataset: Dataset, templates: TemplateCollection
    ) -> tuple[list[tuple[str, TemplateCollection]], tuple[str, str]]:
        """Finds the templates that expects the majority label for a given sample. We check the first 100 samples.
        We work with the assumption that if the labels are the same for the first 100 samples they are the same for all samples
        """
        samples = dataset.select(range(min(100, len(dataset))))
        majority_templates = list(templates.templates.items())
        for sample in samples:
            if not majority_templates:
                return [], ("", "")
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
            majority_label = max(
                templates_by_label, key=lambda k: len(templates_by_label[k])
            )
            majority_templates = templates_by_label[majority_label]
        # For logging purpose we return the first sample with a majority template applied
        majority_example = majority_templates[0][1].apply(samples[0])
        return majority_templates, majority_example


def make_tokenize_function(
    tokenizer: PreTrainedTokenizerFast,
    good_templates: list[tuple[str, TemplateCollection]],
    dataset_id: str,
    subset: str,
):
    """Helper function to create a tokenize function for the dataset mapping."""

    def tokenize_function(sample: dict) -> dict:
        """Tokenizes a single sample with all good templates."""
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
        return {
            "tokens": example_tokens,
            "prompt": example_prompt,
            "templates": template_ids,
        }

    return tokenize_function
