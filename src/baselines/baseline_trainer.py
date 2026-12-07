import sys

import torch
from omegaconf import DictConfig
from torchtune import config, training, utils

from custom_full_finetune_distributed import FullFinetuneRecipeDistributed
from src.baselines.coin_train import CoinLoss
from src.train.models import merge_model_config
from src.train.prob_utils import js_divergence, per_example_avg_probs


class BaselineTrainer(FullFinetuneRecipeDistributed):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._grad_scaler = training.scale_grads_
        self._clip_grad_norm = cfg.get("clip_grad_norm", None)
        self._do_gradient_manipulation = False
        if cfg.batch_mode == "ppcl":
            self._train_step_fn = self._ppcl_step
        else:
            self._train_step_fn = self._baseline_step

    def setup(self, cfg: DictConfig) -> None:
        super().setup(cfg)
        if self._compile_scale_grads:
            self._grad_scaler = torch.compile(self._grad_scaler, backend=self._compile_backend)
        self._loss_train_fn = self.make_loss_fn(cfg)

        self._ce_loss_factor = cfg.ppcl.ce_loss_factor
        self._js_loss_factor = cfg.ppcl.js_loss_factor

    def make_loss_fn(self, cfg: DictConfig) -> torch.nn.Module:
        def loss_fn(outputs: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"loss": self._loss_fn(outputs, labels)}

        def coin_loss_fn(outputs: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
            return self.coin_loss._coin_loss(outputs, labels)

        if cfg.batch_mode == "coin":
            coin_cfg = cfg.get("coin", {})
            self.coin_loss = CoinLoss(
                self._loss_fn,
                ignore_index=self._ignore_index,
                pool_mode=coin_cfg.get("pool_mode", "lm"),
                temperature=coin_cfg.get("temperature", 0.05),
                contrastive_loss_ratio=coin_cfg.get("contrastive_loss_ratio", 1000.0),
            )
            return coin_loss_fn
        return loss_fn

    def _baseline_step(self, batch: tuple[dict[str, torch.Tensor]]) -> None:
        _, losses = self._model_forward(batch[0])
        losses["loss"].backward()
        self._metrics.log_baseline_step_metrics(losses)

    def _ppcl_step(self, batches: list[dict[str, torch.Tensor]]) -> None:
        total_instruction_loss = torch.tensor(0.0, device=self._device)
        total_num_tokens = 0
        avg_probs_per_template = []

        for batch in batches:
            outputs, losses = self._model_forward(batch)
            total_instruction_loss += losses["loss"]
            total_num_tokens += losses["num_tokens"]

            mask = batch["labels"] != self._ignore_index
            answer_logits: torch.Tensor = self._model_module.output(outputs.view(-1, outputs.size(-1))[mask.view(-1)])
            avg_probs_per_template.append(per_example_avg_probs(answer_logits, mask.sum(dim=1), mask.size(0)))

        num_templates = len(avg_probs_per_template)
        js_total = torch.tensor(0.0, device=self._device)
        num_pairs = 0
        for i in range(num_templates):
            for j in range(i + 1, num_templates):
                for b in range(avg_probs_per_template[i].size(0)):
                    js_total += js_divergence(avg_probs_per_template[i][b], avg_probs_per_template[j][b])
                    num_pairs += 1
        js_loss = (js_total / num_pairs if num_pairs > 0 else js_total) * total_num_tokens * self._js_loss_factor

        total_instruction_loss *= self._ce_loss_factor

        current_loss = total_instruction_loss + js_loss
        current_loss.backward()
        self._metrics.log_baseline_step_metrics(
            {
                "loss": current_loss,
                "num_tokens": total_num_tokens,
                "instruction_loss": total_instruction_loss.detach(),
                "js_loss": js_loss.detach(),
            }
        )

    def _model_forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if "templates" in batch:
            batch.pop("templates")
        utils.batch_to_device(batch, self._device)
        attention_mask = batch["attention_mask"]
        seq_len = attention_mask.size(1)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=attention_mask.device)).bool()
        attention_mask = attention_mask[:, None, :] & causal_mask

        with self.activations_handling_ctx:
            outputs = self._model(tokens=batch["tokens"], mask=attention_mask)
        losses = self._loss_train_fn(outputs, batch["labels"])
        current_num_tokens = (batch["labels"] != self._ignore_index).sum()
        losses = {key: value * current_num_tokens for key, value in losses.items()}
        losses["num_tokens"] = current_num_tokens
        return outputs, losses


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
        - Model-specific overrides are applied from models.py based on model_name
    """
    assert (
        cfg.get("model_name") is not None
    ), "model_name must be specified in the config to merge model-specific configurations."
    cfg = merge_model_config(cfg)

    config.log_config(recipe_name="BaselineTrainer", cfg=cfg)
    recipe = BaselineTrainer(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
