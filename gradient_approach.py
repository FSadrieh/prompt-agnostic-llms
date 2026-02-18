import sys

import torch
from omegaconf import DictConfig
from torchtune import config

from src.custom_full_finetune_distributed import FullFinetuneRecipeDistributed
from src.train.models import merge_model_config


class GradientBasedFullFinetune(FullFinetuneRecipeDistributed):
    """
    Specialized recipe for gradient-based fine-tuning approach.
    """

    def __init__(self, cfg: DictConfig) -> None:
        """Initialize base recipe with TorchTune functionality."""
        super().__init__(cfg)
        self.set_gradient_aggregation(cfg.gradient_aggregation_type)

        if cfg.train_data_mode != "single_template_batches":
            raise ValueError(
                "The 'single_template_batches' mode is must be used with the gradient_approach.py. Please use the loss_approach.py recipe for other modes."
            )
        self.train_data_mode = cfg.train_data_mode

    def _get_inner_training_loop(self):
        def _inner_train_gradient_approach(
            batch_idx: int,
            template_grouped_batches: list[dict[str, torch.Tensor]],
            running_metrics: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            """
            Special training loop for gradient-based fine-tuning. Note this assumes template_grouped_batches.
            This means that each micro batch only contains one template with multiple data points.
            We calculate gradients for each template in the batch and then aggregate them.

            batch_idx: int: Keeps track when to perform an optimizer step
            template_grouped_batches:  list[dict[str, torch.Tensor]]: List of the single template batches
            running_metrics: dict[str, torch.Tensor]: Metrics collected over the course of training

            Returns:
                running_metrics: dict[str, torch.Tensor]: Updated running metrics
            """
            running_metrics, metrics_per_template = (
                self._get_gradients_and_metrics_per_template(
                    template_grouped_batches, running_metrics, batch_idx
                )
            )

            # Aggregate the gradients for all templates in the batch
            if self.grads.numel() == 0:
                self.grads = self.aggregate(metrics_per_template["grads"])
            else:
                self.grads += self.aggregate(metrics_per_template["grads"])
            del metrics_per_template  # Free up memory

            if (batch_idx + 1) % self._gradient_accumulation_steps == 0:
                # Reattach gradients to model to prepare for optimizer step
                with torch.no_grad():
                    grad_pointer = 0
                    for parameter in self._model.parameters():
                        if parameter.requires_grad:
                            parameter_length = parameter.numel()
                            parameter.grad = self.grads[
                                grad_pointer : grad_pointer + parameter_length
                            ].view_as(parameter)
                            grad_pointer += parameter_length

                # Reset grads storage
                self.grads = torch.tensor([])

            return running_metrics

        return _inner_train_gradient_approach

    # ==================== CLASS HELPERS ====================

    def set_gradient_aggregation(
        self,
        gradient_aggregation_type: str,
    ):
        """
        Provides the gradient aggregation function with different aggregations based on the gradient_aggregation_type.
        """

        def mean_aggregation(grads_per_template: torch.Tensor):
            return grads_per_template.mean(dim=0)

        if gradient_aggregation_type == "mean":
            _aggregate = mean_aggregation
        else:
            raise ValueError(
                f"Unknown gradient aggregation method: {gradient_aggregation_type}. Supported methods are 'mean'."
            )

        def aggregate(grads_per_template: list[torch.Tensor]):
            return _aggregate(grads_per_template)

        self.aggregate = aggregate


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

    config.log_config(recipe_name="GradientBasedFullFinetune", cfg=cfg)
    recipe = GradientBasedFullFinetune(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
