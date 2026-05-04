import os

import torch
from datasets import Dataset

from src.data.utils import apply_template_mode, log_done, log_error, make_labels, padding_helper


def prepare_coin_data(
    tokenized_dataset: Dataset,
    coin_dataset_path: str,
    batch_size: int,
    num_majority_templates: int,
    preprocessing_workers: int,
    seed: int,
    finetune_pad_token_id: int,
    label_pad_token_id: int,
) -> Dataset:
    """Prepares the dataset for CoIN training by creating batches of samples and their corresponding negative samples."""
    os.makedirs(coin_dataset_path, exist_ok=True)
    if num_majority_templates < 3:
        log_error(
            coin_dataset_path,
            ValueError(f"num_majority_templates must be at least 3 for CoIN training, but got {num_majority_templates}."),
        )
        raise ValueError(f"num_majority_templates must be at least 3 for CoIN training, but got {num_majority_templates}.")

    # 1. Step; Filter all non-majority templates
    filtered_dataset = apply_template_mode(
        tokenized_dataset,
        num_majority_templates=num_majority_templates,
        template_mode="majority",
        preprocessing_workers=preprocessing_workers,
    )

    # 2. Step: Add labels:
    def add_labels(example):
        labels = [make_labels(example["tokens"][i], example["prompt"][i])[0] for i in range(len(example["tokens"]))]
        answer_tokens = [tok for tok in labels[0] if tok != label_pad_token_id]
        return {"labels": labels, "answer_tokens": answer_tokens}

    dataset_with_labels = filtered_dataset.map(
        add_labels,
        batch_size=batch_size,  # Keep it this way to only need to flush once
        num_proc=preprocessing_workers,
        desc="Adding labels for CoIN dataset",
        load_from_cache_file=False,
    )

    # 3. Step: Group samples by their answer tokens so we can later pair samples with different answers.
    dataset_with_labels = dataset_with_labels.shuffle(seed=seed)
    # It only makes sense to use many workers if we have a lot of samples
    batch_preprocessing_workers = min(
        preprocessing_workers,
        max(1, len(tokenized_dataset) // batch_size // 50),
    )
    dataset = dataset_with_labels.map(
        coin_batching_function(batch_size, finetune_pad_token_id, label_pad_token_id),
        batched=True,
        num_proc=batch_preprocessing_workers,
        desc="Creating batches for CoIN dataset",
        load_from_cache_file=False,
        batch_size=1_000,
        remove_columns=dataset_with_labels.column_names,
    )

    dataset.save_to_disk(coin_dataset_path, num_proc=batch_preprocessing_workers)
    log_done(coin_dataset_path)
    return dataset


def coin_batching_function(batch_size: int, finetune_pad_token_id: int, label_pad_token_id: int):
    def _coin_batching_function(examples):
        """Groups examples into batches for CoIN training.
        For each batch we expect 4 inputs:
        - original: Sample_1 formatted with template_1 and expecting label_1
        - positive: Sample_1 formatted with template_2 and expecting label_1
        - Hard negative: Sample_2 formatted with template_1 and expecting label_2
        - Normal negative: Sample_2 formatted with template_3 and expecting label_2
        """
        batches = []
        unused_idx = set(range(len(examples["tokens"])))
        tokens = []
        labels = []
        for idx_1 in range(len(examples["tokens"])):
            if idx_1 not in unused_idx:
                continue
            tokens_1 = examples["tokens"][idx_1]
            labels_1 = examples["labels"][idx_1]
            for idx_2 in unused_idx:
                if examples["answer_tokens"][idx_1] != examples["answer_tokens"][idx_2]:
                    # We found a pair of samples with different answers, we can use them to create a batch for CoIN training
                    unused_idx.remove(idx_1)
                    unused_idx.remove(idx_2)
                    tokens_2 = examples["tokens"][idx_2]
                    labels_2 = examples["labels"][idx_2]
                    for i in range(len(tokens_1) - 2):
                        tokens.extend(
                            [
                                torch.tensor(tokens_1[i]),
                                torch.tensor(tokens_2[i]),
                                torch.tensor(tokens_1[i + 1]),
                                torch.tensor(tokens_2[i + 2]),
                            ]
                        )
                        labels.extend(
                            [
                                torch.tensor(labels_1[i]),
                                torch.tensor(labels_2[i]),
                                torch.tensor(labels_1[i + 1]),
                                torch.tensor(labels_2[i + 2]),
                            ]
                        )
                        # Since we can check that batch_size is divisible by 4, we can directly flush the batch when
                        # we reach the batch size. We also do not flush in the end to avoid having incomplete batches
                        # We need to pad left as we take the pooled hidden state of the last token,
                        # so we want to make sure that the last token is not a pad token
                        if len(tokens) == batch_size:
                            tokens = padding_helper(tokens, pad_token_id=finetune_pad_token_id, pad_right=False)
                            attention_mask = tokens.ne(finetune_pad_token_id)
                            batches.append(
                                {
                                    "tokens": tokens,
                                    "attention_mask": attention_mask,
                                    "labels": padding_helper(labels, pad_token_id=label_pad_token_id, pad_right=False),
                                }
                            )
                            tokens = []
                            labels = []
                    break
        return {"batches": batches}

    return _coin_batching_function
