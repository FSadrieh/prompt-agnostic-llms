import torch
from omegaconf import DictConfig
from torchtune import utils
from transformers import AutoModelForCausalLM, set_seed

logger = utils.get_logger("DEBUG")


class Generation:
    "This class handles all generation."

    def __init__(self) -> None:
        self._tokenizer.pad_id = self._tokenizer.eos_id


def generate(
    self, batch: dict[str, torch.Tensor], batch_idx: int, template_name: str
) -> float:
    """
    Generate while training to log EM and F1 scores. Returns the exact match for the batch.
    """
    prompts = batch["prompt"]
    labels = batch["generation_label"]
    attention_mask = prompts.ne(self._tokenizer.pad_id).long()

    predictions = self.generator.generate(
        prompts=prompts,
        attention_mask=attention_mask,
        max_new_tokens=labels.shape[1],
    )

    # Decode labels and predictions
    pred_text = [
        decode_with_truncation(self._tokenizer, p) for p in predictions.tolist()
    ]
    label_text = [
        decode_with_truncation(self._tokenizer, label) for label in labels.tolist()
    ]

    # Get it into the squad format
    squad_label = [
        {"id": str(i), "answers": {"text": [text], "answer_start": [0]}}
        for i, text in enumerate(label_text)
    ]
    squad_pred = [
        {"id": str(i), "prediction_text": text} for i, text in enumerate(pred_text)
    ]

    self.squad.update(preds=squad_pred, target=squad_label)
    for i, pred in enumerate(pred_text):
        self.bleu.update(preds=[pred], target=[[label_text[i]]])
    self.rouge.update(preds=pred_text, target=label_text)

    if batch_idx == 0:
        # Takes some time so should be used sparingly
        if self.sanity_check_generation:
            make_sanity_check(
                prompts,
                attention_mask,
                labels,
                predictions,
                self.generator,
                self._tokenizer,
            )

        if self._is_rank_zero:
            self.sample_table_data[template_name] = populate_sample_table(
                self._tokenizer,
                self.global_step,
                predictions[: self.samples_in_sample_table],
                template_name,
                prompts[: self.samples_in_sample_table],
                pred_text[: self.samples_in_sample_table],
                label_text[: self.samples_in_sample_table],
            )

    # Get EM for this batch
    return sum(pred_text[i] == label_text[i] for i in range(len(label_text))) / len(
        label_text
    )


class InferenceRecipe:
    """
    Recipe for generating tokens from a dense Transformer-based LLM.

    Currently this recipe supports single-GPU generation only. Speculative
    decoding is not supported.

    For more details on how to use this recipe for generation, please see our
    tutorial: https://pytorch.org/torchtune/main/tutorials/e2e_flow.html#generation

    For using this recipe with a quantized model, please the following section of
    the above tutorial:
    https://pytorch.org/torchtune/main/tutorials/e2e_flow.html#speeding-up-generation-using-quantization
    """

    def __init__(self, cfg: DictConfig, device, dtype, seed) -> None:
        self.cfg = cfg
        self._device = device
        self._dtype = dtype
        self._seed = seed

    def setup(self, checkpoint_dir: str, pad_token: int, eos_token: int):
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint_dir, torch_dtype=self._dtype
        ).to(self._device)
        self.model.config.pad_token_id = pad_token
        self.pad_token = pad_token
        self.eos_token = eos_token
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompts, attention_mask, max_new_tokens, position_ids=None):
        set_seed(self._seed)
        predictions = self.model.generate(
            input_ids=prompts,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=self.cfg.generation.do_sample,
            temperature=self.cfg.generation.temperature,
            top_k=self.cfg.generation.top_k,
            pad_token_id=self.pad_token,
            eos_token_id=self.eos_token,
            position_ids=position_ids,
        )
        return predictions[:, prompts.shape[1] :]
