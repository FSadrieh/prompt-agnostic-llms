import sys

import torch
from omegaconf import DictConfig
from torch import nn
from torchtune import config, utils

from src.custom_full_finetune_distributed import FullFinetuneRecipeDistributed
from src.train.models import merge_model_config
from src.train.utils import calculate_custom_losses


class LossBasedFullFinetune(FullFinetuneRecipeDistributed):
    """
    Specialized recipe for gradient-based fine-tuning approach.
    """

    def __init__(self, cfg: DictConfig) -> None:
        """Initialize base recipe with TorchTune functionality."""
        super().__init__(cfg)

        # The calculate loss allows us to combine different loss functions
        self._calculate_loss = self._get_calculate_loss(cfg.loss_type)
        self.custom_loss = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")

        if cfg.train_data_mode == "single_template_batches":
            raise ValueError(
                "The 'single_template_batches' mode is not supported in the loss_approach.py. Please use the gradoient_approach.py recipe for this mode."
            )
        self.train_data_mode = cfg.train_data_mode

    def _get_inner_training_loop(self):
        def _inner_train_loss_approach(
            batch_idx: int,
            batch: dict[str, torch.Tensor],
            running_metrics: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            batch.pop("templates", None)
            utils.batch_to_device(batch, self._device)

            with self.context_parallel_manager(list(batch.values())):
                # Calculate the number of unmasked tokens in the current batch
                current_num_tokens = (
                    batch["labels"] != self._loss_fn.ignore_index
                ).sum()
                loss, logits = self._loss_step(batch)

                if self.train_data_mode == "single_template_batches":
                    current_metrics = calculate_custom_losses(
                        self.custom_loss,
                        logits,
                        batch["labels"],
                        batch["sample_count"].tolist(),
                    )
                elif self.train_data_mode == "only_single_template":
                    current_metrics = {}

                current_metrics["loss"] = loss

                # Loss is normalized by default so we multiply by the number of tokens
                # This way we can normalize by the total number of tokens if we're accumulating gradients
                # This is done in the optimizer step
                current_metrics = {
                    k: v * current_num_tokens for k, v in current_metrics.items()
                }
                current_metrics["num_tokens"] = current_num_tokens

                # Calculate the loss to backpropagate based on the metrics
                current_loss = self._calculate_loss(current_metrics)
                current_loss.backward()

                # Add the current metrics to the running metrics
                for key, value in current_metrics.items():
                    running_metrics[key] = (
                        running_metrics.get(key, torch.tensor(0.0, device=self._device))
                        + value
                    )

            return running_metrics

        return _inner_train_loss_approach

    # ==================== HELPERS ====================

    def _get_calculate_loss(self, loss_type):
        def normal_loss(metrics):
            return metrics["loss"]

        def variance_loss(metrics):
            return metrics["loss"] + metrics["variance_loss"]

        if loss_type == "default" or self.train_data_mode == "only_single_template":
            return normal_loss
        if loss_type == "variance":
            return variance_loss
        raise ValueError(
            f"Unknown loss type: {loss_type}. Supported types are 'default' and 'variance'."
        )


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
        - Model-specific overrides are applied from models.py based on model_name
    """
    assert cfg.get("model_name") is not None, (
        "model_name must be specified in the config to merge model-specific configurations."
    )

    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="LossBasedFullFinetune", cfg=cfg)
    recipe = LossBasedFullFinetune(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
