import torch
from transformers import AutoModelForCausalLM, set_seed

from src.data.tokenizer import BaseTokenizer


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

    def setup_tokenizer(self, tokenizer: BaseTokenizer):
        self._tokenizer = tokenizer

    def setup_model(self, checkpoint_dir: str):
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, dtype=self._dtype).to(self._device)
        self.model.config.pad_token_id = self._tokenizer.pad_id
        self.model.config.eos_token_id = self._tokenizer.eos_id
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompts, labels, max_new_tokens, position_ids=None):
        attention_mask = prompts.ne(self._tokenizer.pad_id).long()
        # Decode labels and predictions
        set_seed(self._seed)
        sampling_kwargs = dict(temperature=self._temperature, top_k=self._top_k) if self._do_sample else {}
        predictions = self.model.generate(
            input_ids=prompts,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=self._do_sample,
            pad_token_id=self._tokenizer.pad_id,
            eos_token_id=self._tokenizer.eos_id,
            position_ids=position_ids,
            **sampling_kwargs,
        )
        predictions = predictions[:, prompts.shape[1] :]

        pred_text = [self._tokenizer.decode_with_truncation(p) for p in predictions.tolist()]
        label_text = [self._tokenizer.decode_with_truncation(label) for label in labels.tolist()]
        return pred_text, label_text, predictions
