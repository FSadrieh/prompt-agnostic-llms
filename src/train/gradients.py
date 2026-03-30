import torch
import torch.nn as nn

from collections.abc import Callable


class Gradients:
    """
    Helper for all gradient related operations, including:
        1. Getting the gradients from the model and storing them per template
        2. Aggregating the gradients across templates using different aggregation functions
        3. Setting the aggregated gradients back to the model parameters
    """

    def __init__(
        self,
        model: nn.Module,
        world_size: int,
        rank: int,
        should_shard_aggregation: bool,
        gradient_aggregation_type: str,
        shard_size: int,
    ) -> None:
        # Distributed config
        self.world_size = world_size
        self.rank = rank
        self.gradient_split, self.total_params = self._define_gradient_split(model)

        # Grad storage
        self.local_grads = torch.tensor([])
        self.gradients_per_template = []

        # Aggregation config
        self.should_shard_aggregation = should_shard_aggregation
        self.aggregate = self.set_gradient_aggregation(
            gradient_aggregation_type, shard_size
        )

    def get_gradients(self, model):
        """Get the gradients of all trainable parameters, flatten and concatenate into a single vector.
        If world_size > 1, we split the gradients across ranks.
        """
        grads_per_parameter: list[torch.Tensor] = []
        rank_start_param, rank_stop_param = self.gradient_split[self.rank]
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
        self.gradients_per_template.append(
            torch.cat([g.view(-1) for g in grads_per_parameter])
        )

    def _define_gradient_split(self, model) -> tuple[list[tuple[int, int]], int]:
        """Define how to split the gradients across ranks for distributed training.
        We try to put roughly equal number of parameter values on each rank, while keeping the parameters together"""
        # We first determine the number of individual parameter values
        param_sizes = [p.numel() for p in model.parameters() if p.requires_grad]
        total_params = sum(param_sizes)
        params_per_rank = total_params // self.world_size
        # Then we assign parameters to ranks, with two objectives: 1. Keep parameters together, 2. Have roughly equal number of parameter values on each rank
        gradient_split = []
        current_rank = 0
        param_count = 0
        start_param_count = 0
        for size in param_sizes:
            if (
                param_count + size > params_per_rank * (current_rank + 1)
                and current_rank < self.world_size - 1
            ):
                gradient_split.append((start_param_count, param_count))
                current_rank += 1
                start_param_count = param_count

            param_count += size
        gradient_split.append((start_param_count, total_params))
        return gradient_split, total_params

    def set_gradients(self, model) -> None:
        with torch.no_grad():
            if self.world_size <= 1:
                # If the local gradients already contain the full gradient, we can skip the all_reduce step
                global_grads = self.local_grads
            else:
                global_grads = torch.zeros(
                    self.total_params,
                    dtype=self.local_grads.dtype,
                    device=self.local_grads.device,
                )
                rank_start_param, rank_stop_param = self.gradient_split[self.rank]
                global_grads[rank_start_param:rank_stop_param] = self.local_grads
                torch.distributed.all_reduce(global_grads)

            grad_pointer = 0
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter_length = parameter.numel()
                    parameter.grad = global_grads[
                        grad_pointer : grad_pointer + parameter_length
                    ].view_as(parameter)
                    grad_pointer += parameter_length

        # Reset grads storage
        self.local_grads = torch.tensor([])

    def aggregate_gradients(self) -> dict[str, float]:
        """Aggregate the gradients across templates using the specified aggregation function."""
        grads_per_template = torch.stack(self.gradients_per_template)
        gradient_metrics = self.calculate_gradient_metrics(grads_per_template)
        aggregated_grads, agg_metrics = self.aggregate(grads_per_template)
        for key, value in agg_metrics.items():
            gradient_metrics[key] = value
        if self.local_grads.numel() == 0:
            self.local_grads = aggregated_grads
        else:
            self.local_grads += aggregated_grads

        # Reset gradients per template storage
        self.gradients_per_template = []
        return gradient_metrics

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

        if self.should_shard_aggregation:
            _aggregate = shard_aggregation_fn(_aggregate)

        return _aggregate

    def calculate_gradient_metrics(
        self, grads_per_template: torch.Tensor
    ) -> dict[str, float]:
        # Metrics over all gradients
        mean_grad = grads_per_template.mean(dim=0, keepdim=True)
        grad_norms = grads_per_template.norm(dim=1)
        grad_norms_mean = grad_norms.mean()
        grad_norms_std = grad_norms.std()
        del grad_norms
        cos_sims = torch.nn.functional.cosine_similarity(
            grads_per_template, mean_grad, dim=1
        )
        cos_sims_mean = cos_sims.mean()
        cos_sims_std = cos_sims.std()
        del cos_sims
        l2_dists = torch.norm(grads_per_template - mean_grad, dim=1)
        l2_dists_mean = l2_dists.mean()
        l2_dists_std = l2_dists.std()
        del l2_dists
        grad_variance = grads_per_template.var(dim=0).mean()

        # Metrics over gradients per parameter
        # zero_gradient_pct = 1.0 - grads_per_template.count_nonzero() / grads_per_template.numel()

        gradient_metrics = {
            "grad/norms_mean": grad_norms_mean.item(),
            "grad/norms_std": grad_norms_std.item(),
            "grad/cos_sims_mean": cos_sims_mean.item(),
            "grad/cos_sims_std": cos_sims_std.item(),
            "grad/l2_dists_mean": l2_dists_mean.item(),
            "grad/l2_dists_std": l2_dists_std.item(),
            "grad/variance": grad_variance.item(),
            # "grad/zero_gradient_pct": zero_gradient_pct,
        }
        del grads_per_template
        del mean_grad

        return gradient_metrics


# AGGREGATION FUNCTIONS
def single_template_aggregation(
    grads_per_template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return grads_per_template[0], {
        "grads/dropped_grads": torch.tensor(
            1 - 1 / grads_per_template.shape[0],
            device=grads_per_template.device,
        )
    }


def mean_aggregation(
    grads_per_template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return grads_per_template.mean(dim=0), {
        "grads/dropped_grads": torch.tensor(0.0, device=grads_per_template.device)
    }


def median_aggregation(
    grads_per_template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return grads_per_template.median(dim=0).values, {
        "grads/dropped_grads": torch.tensor(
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
        "grads/dropped_grads": torch.tensor(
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
        "grads/dropped_grads": 1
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
        "grads/dropped_grads": torch.tensor(
            2 / grads_per_template.shape[0], device=grads_per_template.device
        )
    }
