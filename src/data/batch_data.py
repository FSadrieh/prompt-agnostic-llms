import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerFast

from src.data.utils import log_done


class Batcher:
    """Batches the tokenized dataset according to the specified data mode."""

    def __init__(
        self, tokenizer: PreTrainedTokenizerFast, preprocessing_workers: int, seed: int
    ):
        self.tokenizer = tokenizer
        self.preprocessing_workers = preprocessing_workers
        self.seed = seed
        # Set the pad token id. For Llama we use <|finetune_right_pad_id|> as pad token, for Qwen we use <|fim_pad|>.
        try:
            self.pad_token_id = tokenizer.special_tokens["<|finetune_right_pad_id|>"]
        except KeyError:
            self.pad_token_id = tokenizer.special_tokens["<|fim_pad|>"]

    def batch_data(
        self,
        tokenized_dataset: Dataset,
        batched_dataset_path: str,
        batch_size: int,
        is_training: bool,
        majority_template_count: int,
        template_mode: str,
    ) -> Dataset:
        dataset = tokenized_dataset.map(
            make_preprocess_function(
                self.tokenizer,
                is_training,
                self.pad_token_id,
                majority_template_count,
                template_mode,
            ),
            batched=True,
            batch_size=batch_size,  # Keep it this way to only need to flush once
            remove_columns=tokenized_dataset.column_names,
            num_proc=self.preprocessing_workers,
            desc="Batching dataset",
        )
        dataset = dataset.shuffle(seed=self.seed)
        dataset.save_to_disk(batched_dataset_path, num_proc=self.preprocessing_workers)
        log_done(batched_dataset_path)
        return dataset


def make_preprocess_function(
    tokenizer: PreTrainedTokenizerFast,
    is_training: bool,
    pad_token_id: int,
    majority_template_count: int,
    template_mode: str,
):
    """
    Return the preprocessing function for the dataset.
    As input we have a tokenized lists for each sample (a sample is one general question answer pair). The list contain varying amount of examples (a sample is a concrete prompt for a question answer pair).
    We want to batch the model input guaranteeing that all examples from a sample are in the same batch.
    Therefore, we greedily fill the batch until all examples from the next sample would not fit.
    For training we need the input_ids containing the prompt, the label, the eos token and maybe right padding; the labels (same size as the input_ids), but containing a -100 everywhere except for the label part;
    the attention mask is 1 everywhere for padding; and the sample count (how many examples for each sample are in the batch).
    For generation we need left padded input_ids, the raw labels and the attention mask.

    We get from tokenization a list of examples for each sample. The first majority_template_count examples are the majority templates, the rest are the other templates.
    we can now decide between three template modes:
    1. majority_template_mode: We only use the majority templates.
    2. other_template_mode: We only use the other templates.
    3. all_template_mode: We use all templates.
    """

    def _padding_helper(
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

    def _make_labels(
        example_tokens: list[int], example_prompt: list[int]
    ) -> tuple[torch.tensor, torch.tensor]:
        """Makes the label and generation label.
        Both labels only cover the assistant response and the eot token. For the training label we need to set the rest to -100.
        """
        generation_label = example_tokens[len(example_prompt) : -1]
        # We alo need to shift the labels one to the left, because the model needs to predict the next token. Therefore we add a -100 at the end of the label.
        # The 2 is for the eos token and for the left shift
        label = torch.tensor(
            [-100] * (len(example_prompt) - 1) + generation_label + [-100] * 2
        )

        return label, torch.tensor(generation_label)

    def _flush_batch(batch: dict[str, list[torch.tensor]]) -> dict:
        """
        Takes all lists and makes one batch out of them. Converts the lists to tensors and pads them.
        Input:
        - batch: dict including the following keys:
            - tokens: list of tokenized examples (including prompt, label, eos and maybe right padding)
            - prompt: list of tokenized prompts (including left padding)
            - generation_label: list of tokenized generation labels (the part of the label that the model should generate, without left padding)
            - templates: list of templates for each example
            - sample_count: list of how many examples for each sample in the batch (only needed for single_sample_batch)
        Output:
        - batch: dict with keys "tokens", "labels", "templates", "prompt" and "generation_label". The values are tensors of the corresponding batch data.
        """
        # We find the maximum length in the batch and pad the input
        batch["tokens"] = _padding_helper(
            batch["tokens"],
            pad_right=True,
            pad_id=pad_token_id,
        )
        batch["labels"] = _padding_helper(
            batch["labels"],
            pad_right=True,
            pad_id=-100,
        )
        batch["attention_mask"] = batch["tokens"].ne(pad_token_id)

        if not is_training:
            batch["prompt"] = _padding_helper(batch["prompt"], pad_right=False).long()
            batch["generation_label"] = _padding_helper(
                batch["generation_label"], pad_right=True
            ).long()

        return batch

    def preprocess_function(examples):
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
        single_template_batches = {
            template_name: {
                "tokens": [],
                "labels": [],
                "prompt": [],
                "generation_label": [],
            }
            for template_name in examples["templates"][0]
        }

        # We go through all examples. Each examples is a list of the same input with different templates
        # We now want to put all examples of the same template in the same batch
        for sample_tokens, sample_prompt, sample_templates in zip(
            examples["tokens"],
            examples["prompt"],
            examples["templates"],
        ):
            # We put each template in its own batch
            for example_id, example in enumerate(
                zip(sample_tokens, sample_prompt, sample_templates)
            ):
                # We skip examples according to the template mode. The first majority_template_count examples are the majority templates, the rest are the other templates.
                if (
                    template_mode == "majority_template_mode"
                    and example_id >= majority_template_count
                ):
                    continue
                if (
                    template_mode == "other_template_mode"
                    and example_id < majority_template_count
                ):
                    continue

                example_tokens, example_prompt, example_template = example
                try:
                    single_template_batches[example_template]["tokens"].append(
                        torch.tensor(example_tokens)
                    )
                    label, generation_label = _make_labels(
                        example_tokens, example_prompt
                    )
                    single_template_batches[example_template]["labels"].append(label)
                    if not is_training:
                        single_template_batches[example_template]["prompt"].append(
                            torch.tensor(example_prompt)
                        )
                        single_template_batches[example_template][
                            "generation_label"
                        ].append(generation_label)
                except KeyError:
                    # We make sure each batch has only one dataset. Thus we throw away the first examples of the next dataset and create a smaller batch
                    # We could also flush both batches but would be more work and more small batches
                    pass

        # Flush the batch
        template_batches = []
        for template_name, single_template_batch in single_template_batches.items():
            single_template_batch["templates"] = [template_name] * len(
                single_template_batch["tokens"]
            )
            template_batches.append(_flush_batch(single_template_batch))

        # The brackets are important to tell the map function that the template_batches belong together in one bigger batch
        return {"batches": [template_batches]}

    return preprocess_function
