import os


def get_tokenized_data_path(
    data_location: str, tokenizer_name: str, data_mode: str, firstn_datasets: int
) -> str:
    """Creates the path for the tokenized data"""
    return f"{data_location}/tokenized_{tokenizer_name}_{data_mode}_{firstn_datasets}"


def get_processed_data_path(
    split: str,
    data_mode: str,
    batch_size: int,
    data_location: str,
    tokenizer_name: str,
    firstn_datasets: int,
) -> str:
    base_path = (
        f"{data_location}/processed_{tokenizer_name}_{data_mode}_{firstn_datasets}"
    )
    return os.path.join(f"{base_path}_{batch_size}", split)


def get_batch_size(split: str, batch_sizes: dict[str, int]) -> int:
    if split == "train":
        return batch_sizes["train"]
    elif split == "validation":
        return batch_sizes["validation"]
    return batch_sizes["test"]


def get_data_mode(split: str, train_data_mode: str) -> str:
    # To keep the validation comparable we always use single template batches for validation and testing
    eval_data_mode = "single_template_batches"
    return train_data_mode if split == "train" else eval_data_mode
