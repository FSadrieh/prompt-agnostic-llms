import os

from datasets import Dataset
from print_on_steroids import logger
from promptsource.templates import TemplateCollection
from torchtune.data import Message
from transformers import PreTrainedTokenizerFast

from src.data.utils import log_done, log_error


class Tokenizer:
    """Tokenizes a single HuggingFace dataset"""

    def __init__(
        self,
        tokenizer,
        preprocessing_workers: int,
    ):
        self.tokenizer = tokenizer
        self.preprocessing_workers = preprocessing_workers

    def tokenize_data(
        self,
        dataset: Dataset,
        templates: TemplateCollection,
        dataset_id: str,
        subset: str | None,
        tokenized_dataset_path: str,
    ) -> Dataset:
        """Tokenizes a dataset with the given templates."""
        try:
            tokenize_function = make_tokenize_function(self.tokenizer, templates, dataset_id, subset)
            dataset = dataset.map(
                tokenize_function,
                num_proc=self.preprocessing_workers,
                batched=True,
                batch_size=1,
                remove_columns=dataset.column_names,
                desc="Tokenizing dataset",
            )
            dataset.save_to_disk(tokenized_dataset_path, num_proc=self.preprocessing_workers)
            log_done(tokenized_dataset_path)
            logger.info(f"Tokenized and saved {dataset_id} dataset to disk at {tokenized_dataset_path}.")
            return dataset

        except Exception as e:
            os.makedirs(tokenized_dataset_path, exist_ok=True)
            logger.error(f"Error processing dataset {dataset_id}: {e}")
            log_error(tokenized_dataset_path, e)
            raise e


def make_tokenize_function(
    tokenizer: PreTrainedTokenizerFast,
    templates: list[tuple[str, TemplateCollection]],
    dataset_id: str,
    subset: str | None,
):
    """Helper function to create a tokenize function for the dataset mapping."""

    # Only works for Llama and Qwen tokenizers now, but dont want it to fail silently if we use something else
    assert hasattr(tokenizer, "eot_id") or hasattr(
        tokenizer, "im_end_id"
    ), "Tokenizer must have either an eot_id or im_end_id attribute. "
    eot_id = tokenizer.eot_id if hasattr(tokenizer, "eot_id") else tokenizer.im_end_id

    def tokenize_function(sample: dict) -> dict:
        """Tokenizes a single sample with all good templates. This is where the actual tokenization happens."""
        # As we use batched mapping we get a list of samples with one element
        sample = {k: v[0] if isinstance(v, list) else v for k, v in sample.items()}
        example_tokens, example_prompt, template_ids = [], [], []
        for template_id, template in templates:
            tokens, label = template.apply(sample)
            messages = [
                Message(role="user", content=tokens),
                Message(role="assistant", content=""),
            ]
            prompt = tokenizer.tokenize_messages(messages)[0]
            # We remove the control tokens at the end of the prompt to let the model generate the answer
            if prompt[-2] == eot_id and prompt[-1] == tokenizer.eos_id:
                prompt = prompt[:-2]
            elif prompt[-1] == eot_id:
                prompt = prompt[:-1]
            else:
                raise ValueError(
                    f"Prompt does not end with expected special tokens for sample {sample} with template {template_id}. "
                    f"Got last two tokens {prompt[-2:]} and expected eot token: {eot_id}"
                    f"with maybe a eos token {tokenizer.eos_id}."
                )
            example_prompt.append(prompt)
            messages[1] = Message(role="assistant", content=label)
            example_tokens.append(tokenizer.tokenize_messages(messages)[0])
            template_ids.append(template_id)

        # To be able to reconstruct them later we seperate it with a semi-colon.
        template_ids = [dataset_id + (f"_{subset};" if subset else ";") + t for t in template_ids]
        # As we use batched mapping we need to return lists of the tokenized examples
        return {
            "tokens": [example_tokens],
            "prompt": [example_prompt],
            "templates": [template_ids],
        }

    return tokenize_function
