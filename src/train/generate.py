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
        self._loaded_checkpoint_dir = None

    def setup_tokenizer(self, tokenizer: BaseTokenizer):
        self._tokenizer = tokenizer

    def setup_model(self, checkpoint_dir: str):
        if self._loaded_checkpoint_dir == checkpoint_dir:
            return
        if self._loaded_checkpoint_dir is not None:
            if hasattr(self, "model"):
                del self.model
            if torch.cuda.is_available() and self._device.type == "cuda":
                torch.cuda.empty_cache()
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint_dir, dtype=self._dtype).to(self._device)
        self.model.config.pad_token_id = self._tokenizer.pad_id
        self.model.config.eos_token_id = self._tokenizer.eos_id
        self.model.eval()
        self._loaded_checkpoint_dir = checkpoint_dir

    @torch.inference_mode()
    def score_choices(self, answer_choices_tokens: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        """Scores each answer choice by summing log-probs of its tokens given the prompt.

        Args:
            answer_choices_tokens: [B, N, L] — full prompt+choice sequences, left-padded
            prompt: [B, prompt_len] — prompt-only tokens, left-padded (used to derive prompt lengths)

        Returns:
            scores: [B, N] — sum of log-probs for choice tokens only
        """
        B, N, L = answer_choices_tokens.shape
        prompt_lengths = prompt.ne(self._tokenizer.pad_id).sum(dim=-1)  # [B]
        scores = []
        for n in range(N):
            choice_tokens = answer_choices_tokens[:, n, :]  # [B, L]
            attention_mask = choice_tokens.ne(self._tokenizer.pad_id).long()
            logits = self.model(input_ids=choice_tokens, attention_mask=attention_mask).logits.float()  # [B, L, V]
            log_probs = torch.log_softmax(logits, dim=-1)

            # Shift: position t-1 predicts token t
            token_log_probs = log_probs[:, :-1, :].gather(-1, choice_tokens[:, 1:].unsqueeze(-1)).squeeze(-1)  # [B, L-1]

            # Mask: only score choice tokens (positions after the prompt end)
            seq_lengths = choice_tokens.ne(self._tokenizer.pad_id).sum(dim=-1)  # [B]
            positions = torch.arange(L - 1, device=choice_tokens.device).unsqueeze(0)  # [1, L-1]
            choice_start = L - 1 - seq_lengths + prompt_lengths  # [B]
            choice_mask = (positions >= choice_start.unsqueeze(-1)) & choice_tokens[:, 1:].ne(self._tokenizer.pad_id)

            scores.append((token_log_probs * choice_mask.float()).sum(dim=-1))  # [B]

        scores_tensor = torch.stack(scores, dim=1)  # [B, N]
        valid = answer_choices_tokens.ne(self._tokenizer.pad_id).any(dim=-1)  # [B, N]
        return scores_tensor.masked_fill(~valid, float("-inf"))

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
        return pred_text, label_text
