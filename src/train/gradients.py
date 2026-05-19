import re
from collections.abc import Callable

import torch
import torch.nn as nn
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
        drop_grads_pct: float,
        trim_mode: str,
        gradient_aggregation_type: str,
        shard_size: int,
        clip_grad_norm: float | None,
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
        self._drop_grads_pct = drop_grads_pct
        self._trim_mode = trim_mode
        self._aggregate = self.set_gradient_aggregation(gradient_aggregation_type, shard_size)

        self._clip_grad_norm = clip_grad_norm
        self._grad_scaler = training.scale_grads_

    def setup(self, model: nn.Module, compile_scale_grads: bool, compile_backend: str):
        self._gradient_split, self._total_params = self._define_gradient_split(model)
        self._module_split = self._define_module_split(model)
        if compile_scale_grads:
            self._grad_scaler = torch.compile(self._grad_scaler, backend=compile_backend)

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
        self._gradients_per_template.append(torch.cat([g.view(-1) for g in grads_per_parameter]))

    def _define_gradient_split(self, model: nn.Module) -> tuple[list[tuple[int, int]], int]:
        """Define how to split the gradients across ranks for distributed training.
        We try to put roughly equal number of parameter values on each rank, while keeping the parameters together
        """
        # We first determine the number of individual parameter values
        param_sizes = [p.numel() for p in model.parameters() if p.requires_grad]
        total_params = sum(param_sizes)
        params_per_rank = total_params // self._world_size
        # Then we assign parameters to ranks, with two objectives:
        #   1. Keep parameters together,
        #   2. Have roughly equal number of parameter values on each rank
        gradient_split = []
        current_rank = 0
        param_count = 0
        start_param_count = 0
        for size in param_sizes:
            # We want to put the parameter on the next rank if
            # 1. The current parameter count plus the parameter would exceed the fair split we calculated
            # 2. We are not on the last rank, as the last rank must take all remaining parameters
            # 3. The rank has at least one parameter, to avoid empty ranks which can cause issues with all_reduce
            if (
                param_count + size > params_per_rank * (current_rank + 1)
                and current_rank < self._world_size - 1
                and param_count > 0
            ):
                gradient_split.append((start_param_count, param_count))
                current_rank += 1
                start_param_count = param_count

            param_count += size
        gradient_split.append((start_param_count, total_params))
        return gradient_split, total_params

    def _define_module_split(self, model: nn.Module) -> dict[str, list[tuple[int, int]]]:
        """Map module keys (e.g. 'layer_00/attn') to lists of (global_start, global_end) parameter ranges.

        Parameters within a layer are grouped by type: 'attn', 'mlp', or 'other'.
        Ranges may be non-contiguous if norm layers are interleaved with attention/mlp parameters.
        """
        module_ranges: dict[str, list[tuple[int, int]]] = {}
        param_count = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            m = re.match(r"layers\.(\d+)\.(?:_checkpoint_wrapped_module\.)?(attn|mlp)\.", name)
            key = f"layer_{int(m.group(1)):02d}/{m.group(2)}" if m else "other"
            module_ranges.setdefault(key, []).append((param_count, param_count + p.numel()))
            param_count += p.numel()
        return module_ranges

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
                    parameter.grad = global_grads[grad_pointer : grad_pointer + parameter_length].view_as(parameter)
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

    def aggregate_gradients(self, is_training: bool):
        """Aggregate the gradients using the specified aggregation function.
        Calculates the gradient metrics across templates."""
        grads_per_template = torch.stack(self._gradients_per_template)
        # Reset gradients per template storage
        self._gradients_per_template = []
        agg_metrics = {}
        if is_training:
            aggregated_grads, agg_metrics = self._aggregate(grads_per_template, dropped_grads=0.0)

            if self._local_grads.numel() == 0:
                self._local_grads = aggregated_grads
            else:
                self._local_grads += aggregated_grads
            del aggregated_grads

            self._metrics.log_gradient_aggregation_metrics(agg_metrics)
        else:
            self._metrics.log_gradient_metrics(
                grads_per_template,
                module_split=self._module_split,
                rank_shard=self._gradient_split[self._rank],
            )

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
                grads_per_template: torch.Tensor, dropped_grads: float = 0.0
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
                    shard_aggregated_grads, new_shard_metrics = aggregation_fn(shard, dropped_grads)
                    aggregated_grads[i : i + shard_size] = shard_aggregated_grads
                    for key, value in new_shard_metrics.items():
                        shard_metrics[key] = shard_metrics.get(
                            key, torch.tensor(0.0, device=grads_per_template.device)
                        ) + value * (shard.shape[1] / grads_per_template.shape[1])
                return aggregated_grads, shard_metrics

            return sharded_aggregation_fn

        def get_ties_trim_fn(
            aggregation_fn: Callable,
        ) -> Callable:
            """Wraps an aggregation function in the first TIES step:
            Rrim the gradients by setting the redundant parameters to 0."""

            def ties_trim(
                grads_per_template: torch.Tensor, dropped_grads: float = 0.0
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                parameters = grads_per_template.shape[1]
                # Keep top k elements instead of bottom k elements
                k = int(parameters * self._drop_grads_pct)

                # Find the k-th smallest element by magnitude for each row
                kth_values, _ = grads_per_template.abs().kthvalue(k, dim=1, keepdim=True)
                # Create a mask tensor with True for the top k elements in each row
                mask = grads_per_template.abs() >= kth_values
                masked_grads = grads_per_template * mask
                del kth_values, mask

                return aggregation_fn(masked_grads, dropped_grads + self._drop_grads_pct)

            return ties_trim

        def get_dare_trim_fn(
            aggregation_fn: Callable,
        ) -> Callable:
            """Wraps an aggregation function in to randomly trim the gradients and rescale them afterwards like with DARE."""

            def dare_trim(
                grads_per_template: torch.Tensor, dropped_grads: float = 0.0
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                # As we have some trouble masking all templates at the same time, we do it per template
                masked_grads = torch.zeros_like(grads_per_template)
                for i in range(grads_per_template.shape[0]):
                    mask = torch.bernoulli(torch.full_like(input=grads_per_template[i], fill_value=self._drop_grads_pct)).to(
                        grads_per_template.device
                    )
                    masked_grads[i, :] = torch.div(input=(grads_per_template[i] * (1 - mask)), other=1 - self._drop_grads_pct)
                    del mask
                return aggregation_fn(masked_grads, dropped_grads + self._drop_grads_pct)

            return dare_trim

        def get_random_trim_fn(
            aggregation_fn: Callable,
        ) -> Callable:
            """Wraps an aggregation function in to randomly trim the gradients without rescaling."""

            def random_trim(
                grads_per_template: torch.Tensor, dropped_grads: float = 0.0
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
                drop_mask = torch.rand(
                    grads_per_template.shape,
                    device=grads_per_template.device,
                ) < (1 - self._drop_grads_pct)
                masked_grads = grads_per_template.masked_fill(drop_mask, 0.0)

                return aggregation_fn(masked_grads, dropped_grads + self._drop_grads_pct)

            return random_trim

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

        if not (0.0 <= self._drop_grads_pct < 1.0):
            raise ValueError("drop_grads_pct should be between 0.0 and 1.0")
        if self._drop_grads_pct > 0.0:
            if _aggregate not in [
                single_template_aggregation,
                mean_non_zero_aggregation,
                sign_agreement_aggregation,
            ]:
                raise ValueError(
                    "Currently only single_template_aggregation, mean_non_zero_aggregation and sign_agreement_aggregation"
                    "are supported with drop_grads_pct > 0.0"
                )
            if self._trim_mode == "dare":
                _aggregate = get_dare_trim_fn(_aggregate)
            elif self._trim_mode == "ties":
                _aggregate = get_ties_trim_fn(_aggregate)
            elif self._trim_mode == "random":
                _aggregate = get_random_trim_fn(_aggregate)
            else:
                raise ValueError(f"Unknown trim_mode: {self._trim_mode}. Supported modes are 'random', 'ties', and 'dare'.")
        if self._should_shard_aggregation:
            _aggregate = shard_aggregation_fn(_aggregate)

        return _aggregate


# AGGREGATION FUNCTIONS
def single_template_aggregation(
    grads_per_template: torch.Tensor, dropped_grads: float = 0.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    dropped_grads = torch.tensor(
        1 - 1 / grads_per_template.shape[0] + dropped_grads / grads_per_template.shape[0],
        device=grads_per_template.device,
    )
    return grads_per_template[0], {"grad/dropped_grads": dropped_grads}


def mean_aggregation(
    grads_per_template: torch.Tensor, dropped_grads: float = 0.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return grads_per_template.mean(dim=0), {"grad/dropped_grads": torch.tensor(dropped_grads, device=grads_per_template.device)}


def median_aggregation(
    grads_per_template: torch.Tensor, dropped_grads: float = 0.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # TODO: We have not thought about how to connect to trimming
    return grads_per_template.median(dim=0).values, {
        "grad/dropped_grads": torch.tensor(1 - 1 / grads_per_template.shape[0], device=grads_per_template.device)
    }


def mean_non_zero_aggregation(
    grads_per_template: torch.Tensor, dropped_grads: float = 0.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # As the dropped_grads are set to zero we dont need to integrate them here
    non_zero_counts = (grads_per_template != 0).to(grads_per_template.dtype).sum(dim=0)
    dropped_grads = 1 - non_zero_counts.sum() / grads_per_template.numel()
    return grads_per_template.sum(dim=0) / non_zero_counts.clamp_min(1), {"grad/dropped_grads": dropped_grads}


def sign_agreement_aggregation(
    grads_per_template: torch.Tensor, dropped_grads: float = 0.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Inspired by TIES merging we first elect a sign, by taking the sign of the gradient sum.
    Then we do a disjoint merge, by averaging the gradients that agree with the elected sign, without any zeros.
    """
    sign = grads_per_template.sum(dim=0).sign()
    rows_to_keep = torch.where(sign.unsqueeze(0) > 0, grads_per_template > 0, grads_per_template < 0)
    # To handle cases where gradients cancel each other exactly out and are not zero, we return 0
    rows_to_keep = rows_to_keep & (sign.unsqueeze(0) != 0)
    del sign
    non_zero_counts = rows_to_keep.to(grads_per_template.dtype).sum(dim=0)
    disjoint_aggs = torch.sum(grads_per_template * rows_to_keep, dim=0) / torch.clamp(non_zero_counts, min=1)
    del rows_to_keep
    # As the dropped_grads are set to zero we dont need to integrate them here, as we only look at the non-zero counts.
    dropped_grads = 1 - non_zero_counts.sum() / grads_per_template.numel()
    return disjoint_aggs, {"grad/dropped_grads": dropped_grads}


def variance_aggregation(
    grads_per_template: torch.Tensor, dropped_grads: float = 0.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Removes the top and bottom gradients. For now hard-coded to remove top and bottom gradient per parameter."""
    # TODO: Could get problems if num_templates < 3, need to add a check for that
    # and we have not thought about how to connect to trim_aggregation here
    sorted_grads, _ = grads_per_template.sort(dim=0)
    return sorted_grads[1:-1].mean(dim=0), {
        "grad/dropped_grads": torch.tensor(2 / grads_per_template.shape[0], device=grads_per_template.device)
    }


class FakeGradients(Gradients):
    """A fake gradients class that does not do any gradient manipulation to save compute. Should only used for eval."""

    def get_gradients(self, model: nn.Module):
        pass

    def aggregate_gradients(self, is_training: bool):
        pass
