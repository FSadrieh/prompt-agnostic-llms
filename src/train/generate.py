import torch
from transformers import AutoModelForCausalLM, set_seed


class Generator:
    """
    Loads the model as a HF model and generates predictions.
    """

    def __init__(
        self,
        do_sample: bool,
        temperature: float,
        top_k: int,
        device: torch.device,
        dtype: torch.dtype,
        seed: int,
    ) -> None:
        self._do_sample = do_sample
        self._temperature = temperature
        self._top_k = top_k
        self._device = device
        self._dtype = dtype
        self._seed = seed

    def setup_tokenizer(self, tokenizer):
        self._tokenizer = tokenizer
        self._pad_token = tokenizer.eos_id
        self._eos_token = tokenizer.eos_id

    def setup_model(self, checkpoint_dir: str):
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, torch_dtype=self._dtype).to(self._device)
        self.model.config.pad_token_id = self._pad_token
        self.model.config.eos_token_id = self._eos_token
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompts, labels, max_new_tokens, position_ids=None):
        attention_mask = prompts.ne(self._tokenizer.pad_id).long()
        # Decode labels and predictions
        set_seed(self._seed)
        predictions = self.model.generate(
            input_ids=prompts,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=self._do_sample,
            temperature=self._temperature,
            top_k=self._top_k,
            pad_token_id=self._pad_token,
            eos_token_id=self._eos_token,
            position_ids=position_ids,
        )
        predictions = predictions[:, prompts.shape[1] :]

        pred_text = [decode_with_truncation(self._tokenizer, p) for p in predictions.tolist()]
        label_text = [decode_with_truncation(self._tokenizer, label) for label in labels.tolist()]
        return pred_text, label_text, predictions


def decode_with_truncation(tokenizer, token_ids: list[int]) -> str:
    """
    Decode token IDs with EOS or EOT truncation for compatibility with all tokenizers.
    """
    if tokenizer.eos_id in token_ids:
        token_ids = token_ids[: token_ids.index(tokenizer.eos_id)]
    elif hasattr(tokenizer, "eot_id") and tokenizer.eot_id in token_ids:
        token_ids = token_ids[: token_ids.index(tokenizer.eot_id)]
    elif hasattr(tokenizer, "im_end_id") and tokenizer.im_end_id in token_ids:
        token_ids = token_ids[: token_ids.index(tokenizer.im_end_id)]
    return tokenizer.decode(token_ids)


def populate_sample_table(
    tokenizer,
    global_step: int,
    predictions: torch.Tensor,
    template_name: str,
    prompts: torch.Tensor,
    pred_texts: list[str],
    label_texts: list[str],
) -> list[tuple[int, str, str, str, str, str, int]]:
    """
    Generates the data for the sample table. We return a list of table rows.
    """
    # We want to include special tokens in the predictions
    reversed_special_tokens = {v: k for k, v in tokenizer.special_tokens.items()}
    prompt_texts = [tokenizer.decode(prompt.tolist()) for prompt in prompts]
    pred_text_with_st = [
        "".join(
            (
                tokenizer.decode([p])
                if tokenizer.decode([p]) != ""
                else reversed_special_tokens[p.item() if isinstance(p, torch.Tensor) else p]
            )
            for p in prediction
        )
        for prediction in predictions
    ]
    em_scores = [int(pred.lower() == label.lower()) for pred, label in zip(pred_texts, label_texts)]

    return [
        (global_step, template_name, prompt, pred, pred_with_st, label, em)
        for prompt, pred, pred_with_st, label, em in zip(prompt_texts, pred_texts, pred_text_with_st, label_texts, em_scores)
    ]
