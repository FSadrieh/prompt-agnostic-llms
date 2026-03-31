from typing import Any

import torch
import torch.nn as nn

from collections.abc import Callable
from torchtune import training

from src.train.metrics import Metrics


class Gradients:
    """
    Helper for all gradient related operations, including:
        1. Getting the gradients from the model and storing them per template
        2. Aggregating the gradients across templates using different aggregation functions
        3. Setting the aggregated gradients back to the model parameters
    """

    def __init__(
        self,
        metrics: Metrics,
        world_size: int,
        rank: int,
        should_shard_aggregation: bool,
        gradient_aggregation_type: str,
        shard_size: int,
        clip_grad_norm: float,
    ) -> None:
        self._metrics = metrics
        # Distributed config
        self._world_size = world_size
        self._rank = rank
        self._gradient_split = []
        self._total_params = 0

        # Grad storage
        self._local_grads = torch.tensor([])
        self._gradients_per_template = []

        # Aggregation config
        self._should_shard_aggregation = should_shard_aggregation
        self._aggregate = self.set_gradient_aggregation(
            gradient_aggregation_type, shard_size
        )

        self._clip_grad_norm = clip_grad_norm
        self._grad_scaler = training.scale_grads_

    def setup(self, model: nn.Module, compile_scale_grads: bool, compile_backend: str):
        self._gradient_split, self._total_params = self._define_gradient_split(model)
        if compile_scale_grads:
            self._grad_scaler = torch.compile(
                self._grad_scaler, backend=compile_backend
            )

    def get_gradients(self, model: nn.Module):
        """Get the gradients of all trainable parameters, flatten and concatenate into a single vector.
        If world_size > 1, we split the gradients across ranks.
        """
        grads_per_parameter: list[torch.Tensor] = []
        rank_start_param, rank_stop_param = self._gradient_split[self._rank]
        param_count = 0
        for p in model.parameters():
            if p.requires_grad:
                if rank_start_param <= param_count < rank_stop_param:
                    if p.grad is None:
                        # If the parameter has no gradients we append zeros to keep the alignment
                        grads_per_parameter.append(torch.zeros_like(p).view(-1))
                    else:
                        grads_per_parameter.append(p.grad.detach().clone())

                param_count += p.numel()
        self._gradients_per_template.append(
            torch.cat([g.view(-1) for g in grads_per_parameter])
        )

    def _define_gradient_split(
        self, model: nn.Module
    ) -> tuple[list[tuple[int, int]], int]:
        """Define how to split the gradients across ranks for distributed training.
        We try to put roughly equal number of parameter values on each rank, while keeping the parameters together"""
        # We first determine the number of individual parameter values
        param_sizes = [p.numel() for p in model.parameters() if p.requires_grad]
        total_params = sum(param_sizes)
        params_per_rank = total_params // self._world_size
        # Then we assign parameters to ranks, with two objectives: 1. Keep parameters together, 2. Have roughly equal number of parameter values on each rank
        gradient_split = []
        current_rank = 0
        param_count = 0
        start_param_count = 0
        for size in param_sizes:
            if (
                param_count + size > params_per_rank * (current_rank + 1)
                and current_rank < self._world_size - 1
            ):
                gradient_split.append((start_param_count, param_count))
                current_rank += 1
                start_param_count = param_count

            param_count += size
        gradient_split.append((start_param_count, total_params))
        return gradient_split, total_params

    def set_gradients(self, model: nn.Module, num_tokens: int) -> float | None:
        with torch.no_grad():
            if self._world_size <= 1:
                # If the local gradients already contain the full gradient, we can skip the all_reduce step
                global_grads = self._local_grads
            else:
                global_grads = torch.zeros(
                    self._total_params,
                    dtype=self._local_grads.dtype,
                    device=self._local_grads.device,
                )
                rank_start_param, rank_stop_param = self._gradient_split[self._rank]
                global_grads[rank_start_param:rank_stop_param] = self._local_grads
                torch.distributed.all_reduce(global_grads)

            grad_pointer = 0
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter_length = parameter.numel()
                    parameter.grad = global_grads[
                        grad_pointer : grad_pointer + parameter_length
                    ].view_as(parameter)
                    grad_pointer += parameter_length

        grad_norm = self._scale_and_clip_grads(model, num_tokens)
        # Reset grads storage
        self._local_grads = torch.tensor([])
        return grad_norm

    def _scale_and_clip_grads(self, model: nn.Module, num_tokens: int) -> float | None:
        # Manually scale the gradients from unnormalized loss by total # of tokens
        # The inverse operation of the loss normalization done in each batch
        self._grad_scaler(
            list(model.parameters()),
            self._world_size / num_tokens,
        )

        grad_norm = None
        if self._clip_grad_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(self._clip_grad_norm),
            )
        return grad_norm

    def aggregate_gradients(self):
        """Aggregate the gradients across templates using the specified aggregation function."""
        grads_per_template = torch.stack(self._gradients_per_template)
        # Reset gradients per template storage
        self._gradients_per_template = []
        aggregated_grads, agg_metrics = self._aggregate(grads_per_template)

        if self._local_grads.numel() == 0:
            self._local_grads = aggregated_grads
        else:
            self._local_grads += aggregated_grads

        self._metrics.log_gradient_metrics(grads_per_template, agg_metrics)

    def set_gradient_aggregation(
        self,
        gradient_aggregation_type: str,
        shard_size: int,
    ):
        """
        Provides the gradient aggregation function with different aggregations based on the gradient_aggregation_type.
        """

        # HELPER FUNCTIONS
        def shard_aggregation_fn(
            aggregation_fn: Callable,
        ) -> Callable:
            """Wraps an aggregation function to shard the gradients before applying the aggregation to avoid OOM errors."""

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

        if gradient_aggregation_type == "single":
            _aggregate = single_template_aggregation
        elif gradient_aggregation_type == "mean":
            _aggregate = mean_aggregation
        elif gradient_aggregation_type == "mean_non_zero":
            _aggregate = mean_non_zero_aggregation
        elif gradient_aggregation_type == "median":
            _aggregate = median_aggregation
        elif gradient_aggregation_type == "sign_agreement":
            _aggregate = sign_agreement_aggregation
        elif gradient_aggregation_type == "variance":
            _aggregate = variance_aggregation
        else:
            raise ValueError(
                f"Unknown gradient aggregation method: {gradient_aggregation_type}. "
                f"Supported methods are 'single', 'mean', 'mean_non_zero', 'median', 'sign_agreement', 'variance'."
            )

        if self._should_shard_aggregation:
            _aggregate = shard_aggregation_fn(_aggregate)

        return _aggregate


# AGGREGATION FUNCTIONS
def single_template_aggregation(
    grads_per_template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return grads_per_template[0], {
        "grad/dropped_grads": torch.tensor(
            1 - 1 / grads_per_template.shape[0],
            device=grads_per_template.device,
        )
    }


def mean_aggregation(
    grads_per_template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return grads_per_template.mean(dim=0), {
        "grad/dropped_grads": torch.tensor(0.0, device=grads_per_template.device)
    }


def median_aggregation(
    grads_per_template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return grads_per_template.median(dim=0).values, {
        "grad/dropped_grads": torch.tensor(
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
        "grad/dropped_grads": (
            1
            - grads_per_template.count_nonzero(dim=0).sum() / grads_per_template.numel()
        ).to(grads_per_template.device),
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

    negative_mean = negative_sum / negative_count.clamp_min(1).to(negative_sum.dtype)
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
        "grad/dropped_grads": 1
        - torch.max(positive_count, negative_count).sum()
        / (positive_count.sum() + negative_count.sum()).clamp_min(1),
    }


def variance_aggregation(
    grads_per_template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Removes the top and bottom gradients. For now hard-coded to remove top and bottom gradient per parameter."""
    # TODO: Could get problems if num_templates < 3, need to add a check for that
    sorted_grads, _ = grads_per_template.sort(dim=0)
    return sorted_grads[1:-1].mean(dim=0), {
        "grad/dropped_grads": torch.tensor(
            2 / grads_per_template.shape[0], device=grads_per_template.device
        )
    }
