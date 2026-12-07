import os
import time
from collections import defaultdict

import torch
from datasets import Dataset
from print_on_steroids import logger

from src.data.coin import prepare_coin_data
from src.data.tokenizer import BaseTokenizer
from src.data.utils import (
    get_all_shuffled_template_limit,
    get_template_name_from_template_id,
    is_all_shuffled_mode,
    log_done,
    log_error,
    make_labels,
    pad_answer_choices,
    padding_helper,
    write_properties,
)

MIN_MAJORITY_TEMPLATES = 3


class Batcher:
    """Batches the tokenized dataset according to the specified data mode."""

    def __init__(self, tokenizer: BaseTokenizer, preprocessing_workers: int, seed: int):
        self.preprocessing_workers = preprocessing_workers
        self.seed = seed
        self.finetune_pad_token_id = tokenizer.finetune_pad_id
        self.label_pad_token_id = -100
        self._generation_pad_token_id = tokenizer.pad_id
        self._eos_token_id = tokenizer.eos_id

    def batch_data(
        self,
        prepared_dataset: Dataset,
        individual_dataset_paths: dict,
        split: str,
        data_args: dict,
        num_majority_templates: int,
    ) -> Dataset:
        # It only makes sense to use many workers if we have a lot of samples
        batch_preprocessing_workers = min(
            self.preprocessing_workers,
            max(1, len(prepared_dataset) // data_args["batch_size"] // 50),
        )
        if batch_preprocessing_workers <= 1:
            batch_preprocessing_workers = None

        if data_args.get("template_mode") == "majority" and num_majority_templates < MIN_MAJORITY_TEMPLATES:
            err = ValueError(
                f"num_majority_templates must be at least {MIN_MAJORITY_TEMPLATES} for majority template_mode"
                f", but got {num_majority_templates}."
            )
            os.makedirs(individual_dataset_paths["batched"], exist_ok=True)
            log_error(individual_dataset_paths["batched"], err)
            return Dataset.from_dict({"batches": []})

        if data_args["batch_mode"] == "coin":
            batched_dataset = prepare_coin_data(
                tokenized_dataset=prepared_dataset,
                coin_dataset_path=individual_dataset_paths["batched"],
                batch_size=data_args["batch_size"],
                preprocessing_workers=batch_preprocessing_workers,
                seed=self.seed,
                finetune_pad_token_id=self.finetune_pad_token_id,
                label_pad_token_id=self.label_pad_token_id,
                eos_token_id=self._eos_token_id,
            )
        elif is_all_shuffled_mode(data_args["batch_mode"]):
            batched_dataset = self.batch_all_shuffled(
                prepared_dataset,
                data_args["batch_size"],
                split == "train",
                batch_preprocessing_workers,
                template_limit=get_all_shuffled_template_limit(data_args["batch_mode"]),
            )
        else:
            batched_dataset = prepared_dataset.map(
                make_batch_function(
                    min_batch_size=data_args["batch_size"],
                    finetune_pad_token_id=self.finetune_pad_token_id,
                    label_pad_token_id=self.label_pad_token_id,
                    generation_pad_token_id=self._generation_pad_token_id,
                    is_training=split == "train",
                    batch_mode=data_args["batch_mode"],
                    is_test=split == "test",
                    eos_token_id=self._eos_token_id,
                ),
                batched=True,
                batch_size=data_args["batch_size"],  # Keep it this way to only need to flush once
                remove_columns=prepared_dataset.column_names,
                num_proc=batch_preprocessing_workers,
                desc="Batching dataset",
                load_from_cache_file=False,
            )
        batched_dataset.cleanup_cache_files()
        if len(batched_dataset) == 0:
            err = ValueError("All samples were dropped during batching because they were too short to form a batch.")
            log_error(individual_dataset_paths["batched"], err)
            raise err

        batched_dataset = batched_dataset.shuffle(seed=self.seed)
        batched_dataset.save_to_disk(individual_dataset_paths["batched"], num_proc=batch_preprocessing_workers)
        log_done(individual_dataset_paths["batched"])
        write_properties(
            individual_dataset_paths["properties"],
            {
                "batched": {
                    str(data_args["batch_size"]): {
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "num_batches": len(batched_dataset),
                    }
                }
            },
        )
        logger.info(
            f"Finished batching dataset. It has {len(batched_dataset)} batches."
            f" Theoretically it should have around {len(prepared_dataset) // data_args['batch_size']} batches."
            f" Saved to {individual_dataset_paths['batched']}."
        )
        return batched_dataset

    def batch_all_shuffled(
        self,
        tokenized_dataset: Dataset,
        batch_size: int,
        is_training: bool,
        batch_preprocessing_workers: int,
        template_limit: int | None = None,
    ) -> Dataset:
        separated_dataset = tokenized_dataset.map(
            make_unpack_templates(template_limit),
            num_proc=batch_preprocessing_workers,
            desc="Unpacking templates",
            load_from_cache_file=False,
            batched=True,
            batch_size=1,
            remove_columns=tokenized_dataset.column_names,
        )

        separated_dataset = separated_dataset.shuffle(seed=self.seed)
        dataset = separated_dataset.map(
            make_all_shuffled_batch_function(
                batch_size,
                self.finetune_pad_token_id,
                self.label_pad_token_id,
                self._generation_pad_token_id,
                is_training,
                self._eos_token_id,
            ),
            batched=True,
            batch_size=batch_size,  # Keep it this way to only need to flush once
            remove_columns=separated_dataset.column_names,
            num_proc=batch_preprocessing_workers,
            desc="Batching dataset",
            load_from_cache_file=False,
        )
        return dataset


def make_unpack_templates(template_limit: int | None = None):
    """Build the map function that explodes each multi-template example into one row per template.

    template_limit caps how many templates per example are kept (the first `template_limit`); None keeps all.
    This drives the 'all_shuffled_<n>_templates' modes used to study how the number of templates affects training.
    """

    def unpack_templates(examples: dict) -> dict:
        tokens_out, prompt_out, templates_out = [], [], []
        for sample_tokens, sample_prompt, sample_templates in zip(
            examples["tokens"], examples["prompt"], examples["templates"]
        ):
            limit = len(sample_templates) if template_limit is None else min(template_limit, len(sample_templates))
            for tok, prom, tmpl in zip(sample_tokens[:limit], sample_prompt[:limit], sample_templates[:limit]):
                tokens_out.append(tok)
                prompt_out.append(prom)
                templates_out.append(tmpl)
        return {"tokens": tokens_out, "prompt": prompt_out, "templates": templates_out}

    return unpack_templates


def make_all_shuffled_batch_function(
    min_batch_size: int,
    finetune_pad_token_id: int,
    label_pad_token_id: int,
    generation_pad_token_id: int,
    is_training: bool,
    eos_token_id: int,
):
    """Batch function for the all_shuffled data mode."""

    def batch_function(examples):
        batch = {
            "tokens": [],
            "labels": [],
            "templates": [],
        }

        for example_tokens, example_prompt, example_template in zip(
            examples["tokens"], examples["prompt"], examples["templates"]
        ):
            batch["tokens"].append(torch.tensor(example_tokens))
            label, __ = make_labels(example_tokens, example_prompt, eos_token_id)
            batch["labels"].append(label)
            batch["templates"].append(example_template)

        if len(batch["tokens"]) < min_batch_size:
            return {"batches": []}

        return {
            "batches": [_flush_batch(batch, finetune_pad_token_id, label_pad_token_id, generation_pad_token_id, is_training)]
        }

    return batch_function


def make_batch_function(
    min_batch_size: int,
    finetune_pad_token_id: int,
    label_pad_token_id: int,
    generation_pad_token_id: int,
    is_training: bool,
    batch_mode: str,
    eos_token_id: int,
    is_test: bool = False,
):
    """
    Return the preprocessing function for the dataset.
    As input we have a tokenized lists for each sample (a sample is one general question answer pair).
    The list contain varying amount of examples (a sample is a concrete prompt for a question answer pair).
    We want to batch the model input guaranteeing that all examples from a sample are in the same batch.
    Therefore, we greedily fill the batch until all examples from the next sample would not fit.
    For training we need the input_ids containing the prompt, the label, the eos token and maybe right padding; the labels
    (same size as the input_ids), but containing a -100 everywhere except for the label part;
    the attention mask is 1 everywhere for padding; and the sample count (how many examples for each sample are in the batch).
    For generation we need left padded input_ids, the raw labels and the attention mask.
    """

    def batch_function(examples):
        """
        Goal: Keep all examples of one template together, and organize batches so that all templates of a dataset
        appear within one optimizer step across multiple gradient-accumulation steps.

        The input examples are lists of the tokens, prompts and templates for each sample
        (That means each sample gets one list with all examples for this sample).
        The goal of the single template batch approach is:
        1. Each template has its own batch
        2. All templates of a dataset are in one optimizer step
        3. Different datasets are in one optimizer step

        Therefore, we create single template batches, which are lists of batches (of the specified batch size),
        where each batch contains the examples for one template.
        The single template batches ensures 1 and 2. To ensure 3 we shuffle the single template batches afterwards
        and need to set gradient accumulation steps to > 1.
        """
        # batches is a list of all single template batches
        single_template_batches = {
            get_template_name_from_template_id(template_name): defaultdict(list) for template_name in examples["templates"][0]
        }

        # We go through all examples. Each examples is a list of the same input with different templates
        # We now want to put all examples of the same template in the same batch
        for sample_tokens, sample_prompt, sample_templates, sample_answer_choices, sample_correct_idxs in zip(
            examples["tokens"],
            examples["prompt"],
            examples["templates"],
            examples["answer_choices_tokens"],
            examples["correct_choice_idx"],
        ):
            # We put each template in its own batch
            for example_tokens, example_prompt, example_template, example_answer_choices, example_correct_idx in zip(
                sample_tokens, sample_prompt, sample_templates, sample_answer_choices, sample_correct_idxs
            ):
                try:
                    # We encode the dataset name and example_id in the template name.
                    # We need to extract the template name before we can group by it
                    template = get_template_name_from_template_id(example_template)
                    single_template_batches[template]["tokens"].append(torch.tensor(example_tokens))
                    label, generation_label = make_labels(example_tokens, example_prompt, eos_token_id)
                    single_template_batches[template]["labels"].append(label)
                    single_template_batches[template]["templates"].append(example_template)
                    if not is_training:
                        single_template_batches[template]["prompt"].append(torch.tensor(example_prompt))
                        single_template_batches[template]["generation_label"].append(generation_label)
                        if is_test:
                            single_template_batches[template]["answer_choices_tokens"].append(example_answer_choices)
                            single_template_batches[template]["correct_choice_idx"].append(example_correct_idx)
                except KeyError:
                    # We make sure each batch has only one dataset. As we only want full batches we skip the whole batch
                    return {"batches": []}

        # Flush the batch
        if batch_mode in ["all_in_one_batch", "ppcl"]:
            templates = list(single_template_batches.keys())
            num_templates = len(templates)
            for template_batch in single_template_batches.values():
                if len(template_batch["tokens"]) < min_batch_size:
                    return {"batches": []}
            num_samples = len(single_template_batches[templates[0]]["tokens"])
            samples_per_group = (num_samples + num_templates - 1) // num_templates  # ceil, no samples dropped
            batches = []
            if batch_mode == "all_in_one_batch":
                # We want to create batches with all templates, but as one batch
                for i in range(num_templates):
                    start = i * samples_per_group
                    if start >= num_samples:
                        break
                    end = min(start + samples_per_group, num_samples)
                    group_batch = defaultdict(list)
                    for template_batch in single_template_batches.values():
                        for k in template_batch.keys():
                            group_batch[k].extend(template_batch[k][start:end])
                    batches.append(
                        _flush_batch(
                            dict(group_batch),
                            finetune_pad_token_id,
                            label_pad_token_id,
                            generation_pad_token_id,
                            is_training,
                            is_test,
                        )
                    )
                return {"batches": batches}

            # For ppcl: one group per sample-slice, each group is a list of per-template batches
            for i in range(num_templates):
                start = i * samples_per_group
                if start >= num_samples:
                    break
                end = min(start + samples_per_group, num_samples)
                group = []
                for template in templates:
                    per_template = {
                        k: single_template_batches[template][k][start:end] for k in single_template_batches[template].keys()
                    }
                    group.append(
                        _flush_batch(
                            per_template,
                            finetune_pad_token_id,
                            label_pad_token_id,
                            generation_pad_token_id,
                            is_training,
                            is_test,
                        )
                    )
                batches.append(group)
            return {"batches": batches}

        template_batches = []
        for single_template_batch in single_template_batches.values():
            if len(single_template_batch["tokens"]) < min_batch_size:
                return {"batches": []}
            template_batches.append(
                _flush_batch(
                    dict(single_template_batch),
                    finetune_pad_token_id,
                    label_pad_token_id,
                    generation_pad_token_id,
                    is_training,
                    is_test,
                )
            )
        if batch_mode == "one_at_a_time":
            # We return all batches with only one template each
            return {"batches": template_batches}
        # We return one super batch with all templates for batched
        return {"batches": [template_batches]}

    return batch_function


def _flush_batch(
    batch: dict[str, list[torch.tensor]],
    finetune_pad_token_id: int,
    label_pad_token_id: int,
    generation_pad_token_id: int,
    is_training: bool,
    is_test: bool = False,
) -> dict:
    """
    Takes all lists and makes one batch out of them. Converts the lists to tensors and pads them.
    Input:
    - batch: dict including the following keys:
        - tokens: list of tokenized examples (including prompt, label, eos and maybe right padding)
        - prompt: list of tokenized prompts (including left padding)
        - generation_label: list of tokenized generation labels (the part of the label that the model should generate)
        - templates: list of templates for each example
        - sample_count: list of how many examples for each sample in the batch (only needed for single_sample_batch)
    Output:
    - batch: dict with keys "tokens", "labels", "templates", "prompt" and "generation_label".
            The values are tensors of the corresponding batch data.
    """
    # We find the maximum length in the batch and pad the input
    batch["tokens"] = padding_helper(
        batch["tokens"],
        pad_token_id=finetune_pad_token_id,
        pad_right=True,
    )
    batch["labels"] = padding_helper(
        batch["labels"],
        pad_token_id=label_pad_token_id,
        pad_right=True,
    )
    batch["attention_mask"] = batch["tokens"].ne(finetune_pad_token_id)

    if not is_training:
        batch["prompt"] = padding_helper(
            batch["prompt"],
            pad_token_id=generation_pad_token_id,
            pad_right=False,
        ).long()
        batch["generation_label"] = padding_helper(
            batch["generation_label"],
            pad_token_id=generation_pad_token_id,
            pad_right=True,
        ).long()
        if is_test:
            batch["answer_choices_tokens"] = pad_answer_choices(
                batch["answer_choices_tokens"],
                pad_token_id=generation_pad_token_id,
            )
            batch["correct_choice_idx"] = torch.tensor(batch["correct_choice_idx"], dtype=torch.long)

    return batch
