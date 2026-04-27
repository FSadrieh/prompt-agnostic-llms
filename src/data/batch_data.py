import torch
from datasets import Dataset
from print_on_steroids import logger

from src.data.tokenizer import BaseTokenizer
from src.data.utils import get_template_name_from_template_id, log_done, log_error


class Batcher:
    """Batches the tokenized dataset according to the specified data mode."""

    def __init__(self, tokenizer: BaseTokenizer, preprocessing_workers: int, seed: int):
        self.preprocessing_workers = preprocessing_workers
        self.seed = seed
        self._finetune_pad_token_id = tokenizer.finetune_pad_id
        self._label_pad_token_id = -100
        self._generation_pad_token_id = tokenizer.pad_id

    def batch_data(
        self,
        tokenized_dataset: Dataset,
        batched_dataset_path: str,
        batch_size: int,
        is_training: bool,
    ) -> Dataset:
        # It only makes sense to use many workers if we have a lot of samples
        batch_preprocessing_workers = min(
            self.preprocessing_workers,
            max(1, len(tokenized_dataset) // batch_size // 50),
        )
        dataset = tokenized_dataset.map(
            make_batch_function(
                batch_size,
                self._finetune_pad_token_id,
                self._label_pad_token_id,
                self._generation_pad_token_id,
                is_training,
            ),
            batched=True,
            batch_size=batch_size,  # Keep it this way to only need to flush once
            remove_columns=tokenized_dataset.column_names,
            num_proc=batch_preprocessing_workers,
            desc="Batching dataset",
            load_from_cache_file=False,
        )
        dataset.cleanup_cache_files()
        logger.info(
            f"Finished batching dataset. It has {len(dataset)} batches."
            f" Theoretically it should have around {len(tokenized_dataset) / batch_size} batches."
        )
        if len(dataset) == 0:
            err = ValueError("All samples were dropped during batching because they were too short to form a batch.")
            log_error(batched_dataset_path, err)
            raise err

        dataset = dataset.shuffle(seed=self.seed)
        dataset.save_to_disk(batched_dataset_path, num_proc=batch_preprocessing_workers)
        log_done(batched_dataset_path)
        return dataset


def make_batch_function(
    min_batch_size: int,
    finetune_pad_token_id: int,
    label_pad_token_id: int,
    generation_pad_token_id: int,
    is_training: bool,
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

    def _padding_helper(to_pad: list[torch.Tensor], pad_token_id: int, pad_right=True) -> torch.tensor:
        max_len = max(len(t) for t in to_pad)
        if pad_right:
            padded = [torch.nn.functional.pad(t, (0, max_len - t.shape[0]), value=pad_token_id) for t in to_pad]
        else:
            padded = [torch.nn.functional.pad(t, (max_len - t.shape[0], 0), value=pad_token_id) for t in to_pad]
        return torch.stack(padded)

    def _make_labels(example_tokens: list[int], example_prompt: list[int]) -> tuple[torch.tensor, torch.tensor]:
        """Makes the label and generation label.
        Both labels only cover the assistant response and the eot token. For the training label we need to set the rest to -100.
        """
        generation_label = example_tokens[len(example_prompt) : -1]
        # We alo need to shift the labels one to the left, because the model needs to predict the next token.
        # Therefore we add a -100 at the end of the label. The 2 is for the eos token and for the left shift
        label = torch.tensor([-100] * (len(example_prompt) - 1) + generation_label + [-100] * 2)

        return label, torch.tensor(generation_label)

    def _flush_batch(batch: dict[str, list[torch.tensor]]) -> dict:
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
        batch["tokens"] = _padding_helper(
            batch["tokens"],
            pad_token_id=finetune_pad_token_id,
            pad_right=True,
        )
        batch["labels"] = _padding_helper(
            batch["labels"],
            pad_token_id=label_pad_token_id,
            pad_right=True,
        )
        batch["attention_mask"] = batch["tokens"].ne(finetune_pad_token_id)

        if not is_training:
            batch["prompt"] = _padding_helper(
                batch["prompt"],
                pad_token_id=generation_pad_token_id,
                pad_right=False,
            ).long()
            batch["generation_label"] = _padding_helper(
                batch["generation_label"],
                pad_token_id=generation_pad_token_id,
                pad_right=True,
            ).long()

        return batch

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
            get_template_name_from_template_id(template_name): {
                "tokens": [],
                "labels": [],
                "prompt": [],
                "generation_label": [],
                "templates": [],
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
            for example_tokens, example_prompt, example_template in zip(sample_tokens, sample_prompt, sample_templates):
                try:
                    # We encode the dataset name and example_id in the template name.
                    # We need to extract the template name before we can group by it
                    template = get_template_name_from_template_id(example_template)
                    single_template_batches[template]["tokens"].append(torch.tensor(example_tokens))
                    label, generation_label = _make_labels(example_tokens, example_prompt)
                    single_template_batches[template]["labels"].append(label)
                    single_template_batches[template]["templates"].append(example_template)
                    if not is_training:
                        single_template_batches[template]["prompt"].append(torch.tensor(example_prompt))
                        single_template_batches[template]["generation_label"].append(generation_label)
                except KeyError:
                    # We make sure each batch has only one dataset. As we only want full batches we skip the whole batch
                    return {"batches": []}

        # Flush the batch
        template_batches = []
        for single_template_batch in single_template_batches.values():
            if len(single_template_batch["tokens"]) < min_batch_size:
                return {"batches": []}
            template_batches.append(_flush_batch(single_template_batch))

        # The brackets are important to tell the map function that the template_batches belong together in one bigger batch
        return {"batches": [template_batches]}

    return batch_function
