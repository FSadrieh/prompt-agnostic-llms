import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerFast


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
        batch_size: int,
        data_mode: str,
        is_training: bool,
    ) -> Dataset:
        dataset = tokenized_dataset.map(
            make_preprocess_function(
                batch_size, self.tokenizer, data_mode, is_training, self.pad_token_id
            ),
            batched=True,
            batch_size=batch_size,
            remove_columns=tokenized_dataset.column_names,
            num_proc=self.preprocessing_workers,
            desc="Batching dataset",
        )
        if data_mode == "single_template_batches":
            dataset = dataset.shuffle(seed=self.seed)
        return dataset


def make_preprocess_function(
    batch_size: int,
    tokenizer: PreTrainedTokenizerFast,
    data_mode: str,
    is_training: bool,
    pad_token_id: int,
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
        Both labels only cover the assistant response and the eot token. For the training label we need to set the rest to -100."""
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
        attention_mask = batch["tokens"].ne(pad_token_id)
        # Make attention mask causal by making it lower triangular.
        seq_len = attention_mask.size(1)
        causal_mask = torch.tril(
            torch.ones((seq_len, seq_len), device=attention_mask.device)
        ).bool()
        batch["attention_mask"] = attention_mask[:, None, :] & causal_mask

        if not is_training:
            batch["prompt"] = _padding_helper(batch["prompt"], pad_right=False).long()
            batch["generation_label"] = _padding_helper(
                batch["generation_label"], pad_right=True
            ).long()

        return batch

    def single_sample_batch_preprocess_function(examples):
        """
        single_sample_batch
        Goal: Keep all paraphrasings of one sample together in the same batch.
        The input examples are lists of the tokens, prompts and templates for each sample (That means each sample gets one list with all examples for this sample).
        The goal for single_sample_batch preprocessing is to ensure that in each batch we have all examples for a given sample.
        We do this by greedily filling the batch until the next sample would not fit.
        Mixing datasets in a batch is ensured, by having the examples shuffled, prior to this function.

        only_single_template
        Goal: Only keep one template per sample and put it in a batch. This is used to analyze the effect of training with only one template per sample.

        Both data modes use this function.
        """
        batches = []
        single_sample_batch = {
            "tokens": [],
            "labels": [],
            "prompt": [],
            "generation_label": [],
            "templates": [],
            "sample_count": [],
        }

        for sample_tokens, sample_prompt, sample_templates in zip(
            examples["tokens"],
            examples["prompt"],
            examples["templates"],
        ):
            if data_mode == "only_single_template":
                sample_tokens = [sample_tokens[0]]
                sample_prompt = [sample_prompt[0]]
                sample_templates = [sample_templates[0]]

            # If we have more examples for a give input than micro batch size we can not leave them in one batch
            if len(sample_tokens) > batch_size:
                raise ValueError(
                    f"Examples per sample {len(sample_tokens)} is greater than micro batch size {batch_size}."
                )

            # If the examples of the next sample would not fit in the batch we create a new batch
            # Note: Sample tokens is a list of all examples for this one sample so taking the length we identify how many templates are there
            if len(single_sample_batch["tokens"]) + len(sample_tokens) > batch_size:
                batches.append(_flush_batch(single_sample_batch))
                # Reset everything for the next batch
                single_sample_batch = {
                    "tokens": [],
                    "labels": [],
                    "prompt": [],
                    "generation_label": [],
                    "templates": [],
                    "sample_count": [],
                }

            for example_tokens, example_prompt in zip(sample_tokens, sample_prompt):
                single_sample_batch["tokens"].append(torch.tensor(example_tokens))
                label, generation_label = _make_labels(example_tokens, example_prompt)
                single_sample_batch["labels"].append(label)

                if not is_training:
                    single_sample_batch["prompt"].append(torch.tensor(example_prompt))
                    single_sample_batch["generation_label"].append(generation_label)

            # For each samples we append how many examples it has
            single_sample_batch["sample_count"].append(len(sample_tokens))
            single_sample_batch["templates"].extend(sample_templates)

        # If we have examples left flush them to one last batch
        if single_sample_batch["tokens"]:
            batches.append(_flush_batch(single_sample_batch))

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
        single_template_batches = None
        current_batch_size = 0
        # We go through all examples. Each examples is a list of the same input with different templates
        # We now want to put all examples of the same template in the same batch
        for sample_tokens, sample_prompt, sample_templates in zip(
            examples["tokens"],
            examples["prompt"],
            examples["templates"],
        ):
            # If the batch is full we flush it. On dataset borders it does not need to be full
            if current_batch_size >= batch_size:
                # We append a list of template_batches to the batches
                # Each batch in the template_batches has one template
                template_batches = []
                for (
                    template_name,
                    single_template_batch,
                ) in single_template_batches.items():
                    single_template_batch["templates"] = [template_name] * len(
                        single_template_batch["tokens"]
                    )
                    template_batches.append(_flush_batch(single_template_batch))
                batches.append(template_batches)

                # Reset the single template batch for the next sample
                current_batch_size = 0
                single_template_batches = None

            if not single_template_batches:
                # We know now we are at the start of a new batch so we reset the single_template_batches
                single_template_batches = {
                    template_name: {
                        "tokens": [],
                        "labels": [],
                        "prompt": [],
                        "generation_label": [],
                    }
                    for template_name in sample_templates
                }

            # We put each template in its own batch
            for example_tokens, example_prompt, example_template in zip(
                sample_tokens, sample_prompt, sample_templates
            ):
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
                    pass

            current_batch_size += 1

        # If we have examples left flush them to one last batch
        if single_template_batches and current_batch_size > 0:
            template_batches = []
            for template_name, single_template_batch in single_template_batches.items():
                single_template_batch["templates"] = [template_name] * len(
                    single_template_batch["tokens"]
                )
                template_batches.append(_flush_batch(single_template_batch))
            batches.append(template_batches)

        return {"batches": batches}

    if data_mode in ["single_sample_batch", "only_single_template"]:
        return single_sample_batch_preprocess_function
    if data_mode == "single_template_batches":
        return single_template_batches_preprocess_function
    raise ValueError(
        f"Unknown data mode {data_mode}. Please use 'single_sample_batch' or 'single_template_batches'."
    )
