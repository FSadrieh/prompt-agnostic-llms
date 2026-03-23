import sys
from collections.abc import Callable
import torch
from torch.distributed._tensor import DTensor, Replicate, DeviceMesh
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
        self.set_gradient_aggregation(cfg.gradient_aggregation_type, cfg.shard_size)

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

            num_tokens_in_batch = sum(metrics_per_template["num_tokens"].values())

            # Aggregate the gradients for all templates in the batch
            aggregated_grads, grad_metrics = self.aggregate(
                metrics_per_template["grads"]
            )
            if self.grads.numel() == 0:
                self.grads = aggregated_grads
            else:
                self.grads += aggregated_grads
            del metrics_per_template  # Free up memory
            del aggregated_grads

            for key, value in grad_metrics.items():
                running_metrics[f"grad_metrics/{key}"] = (
                    running_metrics.get(
                        f"grad_metrics/{key}", torch.tensor(0.0, device=value.device)
                    )
                    + value * num_tokens_in_batch
                )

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
        shard_size: int,
    ):
        """
        Provides the gradient aggregation function with different aggregations based on the gradient_aggregation_type.
        """

        # HELPER FUNCTIONS
        def _local_to_dtensor(
            local_tensor: torch.Tensor,
            device_mesh: DeviceMesh,
            placements: tuple[Replicate, ...],
        ) -> torch.Tensor:
            return DTensor.from_local(
                local_tensor,
                device_mesh,
                tuple(Replicate() for _ in placements),
                run_check=False,
            )

        def wrap_aggregation_fn(aggregation_fn: torch.nn.Module) -> Callable:
            def wrapped_aggregation_fn(
                grads_per_template: torch.Tensor,
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                if isinstance(grads_per_template, DTensor):
                    aggregated_grads, metrics = aggregation_fn(
                        grads_per_template._local_tensor
                    )
                    return (
                        _local_to_dtensor(
                            aggregated_grads,
                            grads_per_template.device_mesh,
                            grads_per_template.placements,
                        ),
                        metrics,
                    )
                return aggregation_fn(grads_per_template)

            return wrapped_aggregation_fn

        def shard_aggregation_fn(
            aggregation_fn: Callable,
        ) -> Callable:
            def sharded_aggregation_fn(
                grads_per_template: torch.Tensor,
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                # We need to shard the gradients to avoid OOM errors when calculating some aggregations
                aggregated_grads = torch.zeros(
                    grads_per_template.shape[1],
                    dtype=grads_per_template.dtype,
                    device=grads_per_template.device,
                )
                shard_metrics = {}
                for i in range(0, grads_per_template.shape[1], shard_size):
                    shard = grads_per_template[:, i : i + shard_size]
                    shard_aggregated_grads, new_shard_metrics = aggregation_fn(shard)
                    aggregated_grads[i : i + shard_size] = shard_aggregated_grads
                    for key, value in new_shard_metrics.items():
                        shard_metrics[key] = shard_metrics.get(
                            key, torch.tensor(0.0, device=grads_per_template.device)
                        ) + value * (shard.shape[1] / grads_per_template.shape[1])
                return aggregated_grads, shard_metrics

            return sharded_aggregation_fn

        # AGGREGATION FUNCTIONS
        def single_template_aggregation(
            grads_per_template: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return grads_per_template[0], {
                "dropped_grads": torch.tensor(
                    1 - 1 / grads_per_template.shape[0],
                    device=grads_per_template.device,
                )
            }

        def mean_aggregation(
            grads_per_template: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return grads_per_template.mean(dim=0), {
                "dropped_grads": torch.tensor(0, device=grads_per_template.device)
            }

        def median_aggregation(
            grads_per_template: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return grads_per_template.median(dim=0).values, {
                "dropped_grads": torch.tensor(
                    1 - 1 / grads_per_template.shape[0],
                    device=grads_per_template.device,
                )
            }

        def mean_non_zero_aggregation(
            grads_per_template: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return grads_per_template.sum(dim=0) / grads_per_template.count_nonzero(
                dim=0
            ).clamp_min(1).to(grads_per_template.dtype), {
                "dropped_grads": torch.tensor(
                    1
                    - grads_per_template.count_nonzero(dim=0).sum()
                    / grads_per_template.numel(),
                    device=grads_per_template.device,
                )
            }

        def sign_agreement_aggregation(
            grads_per_template: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            """We do a majority vote on the sign of the gradients per parameter and then calculate the average of the majority grads.

            Ideas for future metrics:
            1. Scale by agreement rate (e.g. if 3 out of 5 templates agree on the sign, we scale the gradient by 0.6)
            2. Do we need to rescale the gradients after the majority vote? (e.g. if we have 5 templates and the majority vote is 3, we can scale the gradients by 5/3 to keep the same overall learning rate)
            3. Do we want to only keep the gradients where there is agreement and set the rest to 0?
            """

            positive_mask = grads_per_template > 0
            positive_count = positive_mask.sum(dim=0)
            positive_sum = torch.where(
                positive_mask,
                grads_per_template,
                torch.zeros(
                    1, dtype=grads_per_template.dtype, device=grads_per_template.device
                ),
            ).sum(dim=0)
            del positive_mask
            positive_mean = positive_sum / positive_count.clamp_min(1).to(
                grads_per_template.dtype
            )
            del positive_sum

            negative_mask = grads_per_template < 0
            negative_count = negative_mask.sum(dim=0)

            negative_sum = torch.where(
                negative_mask,
                grads_per_template,
                torch.zeros(
                    1, dtype=grads_per_template.dtype, device=grads_per_template.device
                ),
            ).sum(dim=0)
            del negative_mask
            del grads_per_template

            negative_mean = negative_sum / negative_count.clamp_min(1).to(
                negative_sum.dtype
            )
            del negative_sum

            use_positive = positive_count > negative_count
            use_negative = negative_count > positive_count

            return torch.where(
                use_positive,
                positive_mean,
                torch.where(
                    use_negative,
                    negative_mean,
                    torch.zeros_like(positive_mean),
                ),
            ), {
                "dropped_grads": 1
                - torch.max(positive_count, negative_count).sum()
                / (positive_count.sum() + negative_count.sum()),
            }

        def variance_aggregation(
            grads_per_template: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            """Removes the top and bottom gradients. For now hard-coded to remove top and bottom gradient per parameter."""
            # TODO: Could get problems if num_templates < 3, need to add a check for that
            sorted_grads, _ = grads_per_template.sort(dim=0)
            return sorted_grads[1:-1].mean(dim=0), {
                "dropped_grads": torch.tensor(
                    2 / grads_per_template.shape[0], device=grads_per_template.device
                )
            }

        if gradient_aggregation_type == "single":
            _aggregate = wrap_aggregation_fn(single_template_aggregation)
        elif gradient_aggregation_type == "mean":
            _aggregate = mean_aggregation  # Handles DTensor internally, no need to wrap
        elif gradient_aggregation_type == "mean_non_zero":
            _aggregate = wrap_aggregation_fn(
                shard_aggregation_fn(mean_non_zero_aggregation)
            )
        elif gradient_aggregation_type == "median":
            _aggregate = wrap_aggregation_fn(shard_aggregation_fn(median_aggregation))
        elif gradient_aggregation_type == "sign_agreement":
            _aggregate = wrap_aggregation_fn(
                shard_aggregation_fn(sign_agreement_aggregation)
            )
        elif gradient_aggregation_type == "variance":
            _aggregate = wrap_aggregation_fn(shard_aggregation_fn(variance_aggregation))
        else:
            raise ValueError(
                f"Unknown gradient aggregation method: {gradient_aggregation_type}. "
                f"Supported methods are 'single', 'mean', 'mean_non_zero', 'median', 'sign_agreement', 'variance'."
            )

        self.aggregate = _aggregate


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
