from collections.abc import Callable
import torch


class GradientHelper:
    """
    Specialized helper for gradient-based fine-tuning.
    """

    def __init__(self, gradient_aggregation_type: str, shard_size: int) -> None:
        """Initialize base recipe with TorchTune functionality."""
        super().__init__()
        self.set_gradient_aggregation(gradient_aggregation_type, shard_size)
        self.local_grads: torch.Tensor = torch.tensor([])
        self.gradient_split, self.total_params = self._define_gradient_split()

        # This indirection is needed to apply torch.compile to scale_grads step.
        self._grad_scaler = training.scale_grads_
        if self._compile_scale_grads:
            self._grad_scaler = torch.compile(
                self._grad_scaler, backend=self._compile_backend
            )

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
            if self.local_grads.numel() == 0:
                self.local_grads = aggregated_grads
            else:
                self.local_grads += aggregated_grads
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
                    if self.world_size <= 1:
                        # If the local gradients already contain the full gradient, we can skip the all_reduce step
                        global_grads = self.local_grads
                    else:
                        global_grads = torch.zeros(
                            self.total_params,
                            dtype=self.local_grads.dtype,
                            device=self.local_grads.device,
                        )
                        rank_start_param, rank_stop_param = self.gradient_split[
                            self.rank
                        ]
                        global_grads[rank_start_param:rank_stop_param] = (
                            self.local_grads
                        )
                        torch.distributed.all_reduce(global_grads)

                    grad_pointer = 0
                    for parameter in self._model.parameters():
                        if parameter.requires_grad:
                            parameter_length = parameter.numel()
                            parameter.grad = global_grads[
                                grad_pointer : grad_pointer + parameter_length
                            ].view_as(parameter)
                            grad_pointer += parameter_length

                # Reset grads storage
                self.local_grads = torch.tensor([])

            return running_metrics

        return _inner_train_gradient_approach

    def get_gradients(self) -> torch.Tensor:
        """Get the gradients of all trainable parameters, flatten and concatenate into a single vector.
        If world_size > 1, we split the gradients across ranks.
        """
        grads_per_parameter: list[torch.Tensor] = []
        rank_start_param, rank_stop_param = self.gradient_split[self.rank]
        param_count = 0
        for p in self._model_module.parameters():
            if p.requires_grad:
                if rank_start_param <= param_count < rank_stop_param:
                    if p.grad is None:
                        # If the parameter has no gradients we append zeros to keep the alignment
                        grads_per_parameter.append(torch.zeros_like(p).view(-1))
                    else:
                        grads_per_parameter.append(p.grad.detach().clone())

                param_count += p.numel()
        return torch.cat([g.view(-1) for g in grads_per_parameter])
    
    def reattach_grads(self):
        self._grad_scaler(
            list(self._model.parameters()),
            self.world_size / running_metrics["num_tokens"],
        )
        if self._clip_grad_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self._model.parameters(),
                max_norm=float(self._clip_grad_norm),
            )

    def _define_gradient_split(self) -> tuple[list[tuple[int, int]], int]:
        """Define how to split the gradients across ranks for distributed training.
        We try to put roughly equal number of parameter values on each rank, while keeping the parameters together"""
        # We first determine the number of individual parameter values
        param_sizes = [
            p.numel() for p in self._model_module.parameters() if p.requires_grad
        ]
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
            _aggregate = single_template_aggregation
        elif gradient_aggregation_type == "mean":
            _aggregate = mean_aggregation
        elif gradient_aggregation_type == "mean_non_zero":
            _aggregate = shard_aggregation_fn(mean_non_zero_aggregation)
        elif gradient_aggregation_type == "median":
            _aggregate = shard_aggregation_fn(median_aggregation)
        elif gradient_aggregation_type == "sign_agreement":
            _aggregate = shard_aggregation_fn(sign_agreement_aggregation)
        elif gradient_aggregation_type == "variance":
            _aggregate = shard_aggregation_fn(variance_aggregation)
        else:
            raise ValueError(
                f"Unknown gradient aggregation method: {gradient_aggregation_type}. "
                f"Supported methods are 'single', 'mean', 'mean_non_zero', 'median', 'sign_agreement', 'variance'."
            )

        self.aggregate = _aggregate
