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
            batch_size=1_000,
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
        batch_counter: list[int] | None = None,
    ) -> dict:
        """
        Takes all lists and makes one batch out of them. Converts the lists to tensors and pads them.
        Input:
        - batch_tokens: list of tokenized examples (including prompt, label, eos and maybe right padding)
        - batch_prompt: list of tokenized prompts (including left padding)
        - batch_generation_label: list of tokenized generation labels (the part of the label that the model should generate, without left padding)
        - batch_templates: list of templates for each example
        - batch_counter: list of how many examples for each sample in the batch (only needed for single_sample_batch)
        Output:
        - batch: dict with keys "tokens", "labels", "templates", "prompt" and "generation_label". The values are tensors of the corresponding batch data.
        """
        # We find the maximum length in the batch and pad the input
        tokens = padding_helper(
            batch_tokens,
            pad_right=True,
            pad_id=pad_token_id,
        )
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

        labels[labels == pad_token_id] = -100
        labels[labels == tokenizer.eos_id] = -100

        batch = {
            "tokens": tokens.long(),
            "labels": labels.long(),
            "templates": batch_templates,
        }
        if not is_training:
            batch["prompt"] = padding_helper(batch_prompt, pad_right=False).long()
            batch["generation_label"] = padding_helper(
                batch_generation_label, pad_right=True
            ).long()
        if batch_counter:
            batch["sample_count"] = batch_counter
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
                if not is_training:
                    batch_prompt.append(torch.tensor(example_prompt))
                    batch_generation_label.append(
                        torch.tensor(
                            make_generation_label(example_tokens, example_prompt)
                        )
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
                if not is_training:
                    single_template_batches[example_idx]["batch_prompt"].append(
                        torch.tensor(example_prompt)
                    )
                    single_template_batches[example_idx][
                        "batch_generation_label"
                    ].append(
                        torch.tensor(
                            make_generation_label(example_tokens, example_prompt)
                        )
                    )

        return {"batches": batches}

    if data_mode in ["single_sample_batch", "only_single_template"]:
        return single_sample_batch_preprocess_function
    if data_mode == "single_template_batches":
        return single_template_batches_preprocess_function
    raise ValueError(
        f"Unknown data mode {data_mode}. Please use 'single_sample_batch' or 'single_template_batches'."
    )
