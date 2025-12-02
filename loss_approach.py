import sys

import torch
from omegaconf import DictConfig
from torchtune import config, utils

from src.custom_full_finetune_distributed import FullFinetuneRecipeDistributed
from src.train_utils import calculate_custom_losses


class LossBasedFullFinetune(FullFinetuneRecipeDistributed):
    """
    Specialized recipe for gradient-based fine-tuning approach.
    """

    def __init__(self, cfg: DictConfig) -> None:
        """Initialize base recipe with TorchTune functionality."""
        super().__init__(cfg)

        # The calculate loss allows us to combine different loss functions
        self._calculate_loss = _get_calculate_loss(cfg.loss_type)

    def _get_inner_training_loop(self):
        def _inner_train_template_batches(
            batch_idx: int,
            batch: dict[str, torch.Tensor],
            running_metrics: dict[str, torch.Tensor],
            grads: None = None,  # Not used in this method, but needed for signature consistency
        ) -> tuple[dict[str, torch.Tensor], None]:
            batch.pop("templates", None)
            utils.batch_to_device(batch, self._device)

            # Loss is normalized by default so we multiply by the number of tokens
            # This way we can normalize by the total number of tokens if we're accumulating gradients
            with self.context_parallel_manager(list(batch.values())):
                loss, logits = self._loss_step(batch)

                metrics = calculate_custom_losses(
                    self.custom_loss,
                    logits,
                    batch["labels"],
                    batch["sample_count"].tolist(),
                )
                metrics["loss"] = loss

                # Calculate the number of unmasked tokens in the current batch
                # and increment the total number of tokens seen in the step
                metrics["current_num_tokens"] = (
                    batch["labels"] != self._loss_fn.ignore_index
                ).sum()
                current_loss = (
                    self._calculate_loss(metrics) * metrics["current_num_tokens"]
                )

                running_metrics = self._optimizer_backward(
                    running_metrics, metrics, current_loss, batch
                )

            # Perform optimizer step if the gradient accumulation step is reached
            if (batch_idx + 1) % self._gradient_accumulation_steps == 0:
                self._optimizer_step(running_metrics)

            return running_metrics, grads

        return _inner_train_template_batches


# ==================== HELPERS ====================


def _get_calculate_loss(loss_type):
    def normal_loss(metrics):
        return metrics["loss"]

    def variance_loss(metrics):
        return metrics["loss"] + metrics["variance"]

    if loss_type == "default":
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
    """
    config.log_config(recipe_name="LossBasedFullFinetune", cfg=cfg)
    recipe = LossBasedFullFinetune(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
