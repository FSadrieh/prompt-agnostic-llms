import os
import time

from datasets import Dataset
from print_on_steroids import logger
from promptsource.templates import TemplateCollection
from torchtune import config
from torchtune.data import Message

from src.data.utils import log_done, log_error, write_properties


class BaseTokenizer:
    def __init__(
        self,
        cfg: dict,
    ):
        self._tokenizer = config.instantiate(cfg)
        self._config = cfg
        self._tokenizer.pad_id = self._tokenizer.eos_id

    @property
    def name(self):
        return self._config._component_.split(".")[-1]

    @property
    def eot_id(self):
        raise NotImplementedError("Subclasses should implement this method.")

    @property
    def pad_id(self):
        return self._tokenizer.pad_id

    @property
    def finetune_pad_id(self):
        raise NotImplementedError("Subclasses should implement this method.")

    @property
    def eos_id(self):
        raise NotImplementedError("Subclasses should implement this method.")

    @property
    def vocab_size(self):
        return self._tokenizer.vocab_size

    def tokenize_messages(self, messages: list[Message], add_end_tokens: bool):
        return self._tokenizer.tokenize_messages(messages, add_end_tokens=add_end_tokens)[0]

    def decode(self, token_ids: list[int]) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=True)

    def decode_with_special_tokens(self, token_ids: list[int]) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=False)

    def decode_with_truncation(self, token_ids: list[int]) -> str:
        if self.eot_id in token_ids:
            token_ids = token_ids[: token_ids.index(self.eot_id)]
        if self.eos_id in token_ids:
            token_ids = token_ids[: token_ids.index(self.eos_id)]
        return self.decode(token_ids)


class LlamaTokenizer(BaseTokenizer):
    def __init__(self, tokenizer_cfg: dict):
        super().__init__(tokenizer_cfg)

    @property
    def eot_id(self):
        return self._tokenizer.eot_id

    @property
    def finetune_pad_id(self):
        return self._tokenizer.special_tokens["<|finetune_right_pad_id|>"]

    @property
    def eos_id(self):
        return self._tokenizer.eos_id


class QwenTokenizer(BaseTokenizer):
    def __init__(self, tokenizer_cfg: dict):
        super().__init__(tokenizer_cfg)

    @property
    def eot_id(self):
        return self._tokenizer.im_end_id

    @property
    def finetune_pad_id(self):
        return self._tokenizer.special_tokens["<|fim_pad|>"]

    @property
    def eos_id(self):
        return self._tokenizer.special_tokens["<|endoftext|>"]


# Tokenize helpers


def get_tokenizer(tokenizer_cfg: dict) -> BaseTokenizer:
    tokenizer_type = tokenizer_cfg._component_.split(".")[-1]
    if "llama" in tokenizer_type:
        return LlamaTokenizer(tokenizer_cfg)
    elif "qwen" in tokenizer_type:
        return QwenTokenizer(tokenizer_cfg)
    else:
        raise ValueError(f"Unsupported tokenizer type: {tokenizer_type}. Only Llama and Qwen tokenizers are supported.")


def tokenize_dataset(
    tokenizer: BaseTokenizer,
    dataset: Dataset,
    templates: list[tuple[str, TemplateCollection]],
    dataset_id: str,
    subset: str | None,
    individual_dataset_paths: dict[str, str],
    preprocessing_workers: int,
    hf_split: str = "train",
    is_test: bool = False,
) -> Dataset:
    """Tokenizes a dataset with the given templates."""
    tokenized_dataset_path = individual_dataset_paths["tokenized"]
    try:
        if "example_id" in dataset.column_names:
            dataset = dataset.remove_columns("example_id")
        dataset = dataset.add_column("example_id", list(range(len(dataset))))
        tokenize_function = make_tokenize_function(tokenizer, templates, dataset_id, subset, hf_split, is_test)
        dataset = dataset.map(
            tokenize_function,
            num_proc=preprocessing_workers,
            batched=True,
            batch_size=1,
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset",
            load_from_cache_file=False,
        )
        dataset.cleanup_cache_files()
        dataset.save_to_disk(tokenized_dataset_path, num_proc=1)
        write_properties(
            individual_dataset_paths["properties"],
            {
                "tokenized": {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "num_samples": len(dataset),
                }
            },
        )
        log_done(tokenized_dataset_path)
        logger.info(f"Tokenized and saved {dataset_id} dataset to disk at {tokenized_dataset_path}.")
        return dataset

    except Exception as e:
        os.makedirs(tokenized_dataset_path, exist_ok=True)
        logger.error(f"Error processing dataset {dataset_id}: {e}")
        log_error(tokenized_dataset_path, e)
        raise


def make_tokenize_function(
    tokenizer: BaseTokenizer,
    templates: list[tuple[str, TemplateCollection]],
    dataset_id: str,
    subset: str | None,
    hf_split: str = "train",
    is_test: bool = False,
):
    """Helper function to create a tokenize function for the dataset mapping."""

    # Only works for Llama and Qwen tokenizers now, but dont want it to fail silently if we use something else

    def tokenize_function(sample: dict) -> dict:
        """Tokenizes a single sample with all good templates. This is where the actual tokenization happens."""
        # As we use batched mapping we get a list of samples with one element
        sample = {k: v[0] if isinstance(v, list) else v for k, v in sample.items()}
        example_tokens, example_prompt, template_ids, example_answer_choices_tokens, example_correct_choice_idxs = (
            [],
            [],
            [],
            [],
            [],
        )
        for template_id, template in templates:
            tokens, label = template.apply(sample)
            messages = [
                Message(role="user", content=tokens),
                Message(role="assistant", content=""),
            ]
            prompt_tokens = tokenizer.tokenize_messages(messages, add_end_tokens=False)
            example_prompt.append(prompt_tokens)
            messages[1] = Message(role="assistant", content=label)
            example_tokens.append(tokenizer.tokenize_messages(messages, add_end_tokens=True))
            template_ids.append(
                f"{dataset_id}_{subset if subset else 'default'}_{hf_split};{template_id};{sample['example_id']}"
            )
            if is_test:
                choices = template.get_answer_choices_list(sample)
                choice_token_list = []
                for choice in choices:
                    messages[1] = Message(role="assistant", content=choice)
                    choice_token_list.append(tokenizer.tokenize_messages(messages, add_end_tokens=True))
                example_answer_choices_tokens.append(choice_token_list)
                correct_idx = next((j for j, c in enumerate(choices) if c.strip().lower() == label.strip().lower()), 0)
                example_correct_choice_idxs.append(correct_idx)
            else:
                example_answer_choices_tokens.append([])
                example_correct_choice_idxs.append(0)

        # As we use batched mapping we need to return lists of the tokenized examples
        return {
            "tokens": [example_tokens],
            "prompt": [example_prompt],
            "templates": [template_ids],
            "answer_choices_tokens": [example_answer_choices_tokens],
            "correct_choice_idx": [example_correct_choice_idxs],
        }

    return tokenize_function
