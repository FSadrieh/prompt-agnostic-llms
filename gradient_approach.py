import sys

import torch
from omegaconf import DictConfig
from torchtune import config, utils

from src.custom_full_finetune_distributed import FullFinetuneRecipeDistributed


class GradientBasedFullFinetune(FullFinetuneRecipeDistributed):
    """
    Specialized recipe for gradient-based fine-tuning approach.
    """

    def __init__(self, cfg: DictConfig) -> None:
        """Initialize base recipe with TorchTune functionality."""
        super().__init__(cfg)
        self.aggregate = get_gradient_aggregation(cfg.gradient_aggregation_type)

    def _get_inner_training_loop(self):
        def _inner_train_data_batches(
            dataset_batch_idx: int,
            dataset_batch: list[dict[str, torch.Tensor]],
            running_metrics: dict[str, torch.Tensor],
            grads,
        ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
            template_metrics: list[dict[str, torch.Tensor]] = []
            grads_per_param = [[] for _ in grads]

            for template_batch in dataset_batch:
                template_batch.pop("templates", None)
                utils.batch_to_device(template_batch, self._device)

                # Loss is normalized by default so we multiply by the number of tokens
                # This way we can normalize by the total number of tokens if we're accumulating gradients
                with self.context_parallel_manager(list(template_batch.values())):
                    loss = self._loss_step(template_batch)[0]

                    metrics: dict[str, torch.Tensor] = {"loss": loss}

                    # Calculate the number of unmasked tokens in the current batch
                    # and increment the total number of tokens seen in the step
                    metrics["current_num_tokens"] = (
                        template_batch["labels"] != self._loss_fn.ignore_index
                    ).sum()
                    current_loss = loss * metrics["current_num_tokens"]

                    template_metrics.append(metrics)

                    running_metrics = self._optimizer_backward(
                        running_metrics, metrics, current_loss, template_batch
                    )
                    grads_per_param = self.get_gradients(grads_per_param, self._model)
                    self._optimizer.zero_grad(set_to_none=True)

            dataset_metrics = calculate_custom_data_batch_losses(
                template_metrics
            )  # TODO: Check how we can use this
            grads = self.aggregate(grads_per_param, grads)

            if (dataset_batch_idx + 1) % self._gradient_accumulation_steps == 0:
                with torch.no_grad():
                    for parameter, grad in zip(self._model.parameters(), grads):
                        if parameter.requires_grad:
                            parameter.grad = (
                                None if grad is None else grad.to(parameter.device)
                            )

                grads = [torch.zeros_like(p) for p in self._model.parameters()]

                self._optimizer_step(running_metrics)

            return running_metrics, grads

        return _inner_train_data_batches

    def get_gradients(self, grads_per_param):
        for i, p in enumerate(self._model.parameters()):
            if p.grad is not None:
                grads_per_param[i].append(p.grad.detach().clone())
        return grads_per_param


# ==================== HELPERS ====================


def get_gradient_aggregation(
    gradient_aggregation_type: str,
):
    """
    Provides the gradient aggregation function with different aggregations based on the gradient_aggregation_type.
    """

    def mean_aggregation(grad_list):
        return torch.stack(grad_list).mean(dim=0)

    if gradient_aggregation_type == "mean":
        _aggregate = mean_aggregation
    else:
        raise ValueError(
            f"Unknown gradient aggregation method: {gradient_aggregation_type}. Supported methods are 'mean'."
        )

    def aggregate(per_param_lists, grads: list[torch.Tensor]) -> list[torch.Tensor]:
        for i, grad_list in enumerate(per_param_lists):
            if grad_list:
                agg = _aggregate(grad_list)
                grads[i].add_(agg)
        return grads

    return aggregate


def calculate_custom_data_batch_losses(
    metrics: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    losses = torch.stack([metric["loss"] for metric in metrics])
    current_num_tokens = torch.Tensor(
        sum(metric["current_num_tokens"] for metric in metrics)
    )
    return {
        "distance": torch.abs(torch.max(losses) - torch.min(losses)),
        "variance": torch.var(losses, unbiased=False),
        "sum": losses.sum(),
        "loss": losses.mean(),
        "mean": losses.mean(),
        "current_num_tokens": current_num_tokens,
    }


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
    """
    config.log_config(recipe_name="GradientBasedFullFinetune", cfg=cfg)
    recipe = GradientBasedFullFinetune(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
