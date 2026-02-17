import debugpy
import torch
from torchmetrics import Accuracy


def wait_for_debugger(is_rank_zero: bool):
    port = 56789
    if is_rank_zero:
        debugpy.listen(("0.0.0.0", port))
        print(
            f"Waiting for client to attach on port {port}... NOTE: if using docker, you need to forward the port with -p {port}:{port}."
        )
        debugpy.wait_for_client()


# Custom loss calculation:
# The distance loss is the absolute difference between the maximum and minimum loss for a sample, so the template with the lowest and highest loss
# The variance loss is the variance of the losses for a sample, so how much the losses differ within a sample
# The sum loss is the sum of the losses for a sample, so how much the losses add up
# We should see a correlation between the distance and variance loss, as a higher distance should lead to a higher variance
# Also the sum and mean loss should be correlated, as a higher sum should lead to a higher mean


def calculate_custom_losses(
    custom_loss, logits, labels, sample_count
) -> dict[str, torch.Tensor]:
    """Calculates custom losses for a batch of data with multiple templates.

    Args:
        custom_loss: The loss function to use for calculating per-token loss. Normal loss with reduction='none'.
        logits: The model outputs of shape (batch_size, seq_len, vocab_size).
        labels: The ground truth labels of shape (batch_size, seq_len).
        sample_count: A list containing the number of samples per template in the batch.
    Returns:
        A dictionary containing the calculated losses:
            - "distance": The average distance loss across templates.
            - "variance": The average variance loss across templates.
            - "sum": The average sum loss across templates.
    """
    per_token_loss = custom_loss(logits.view(-1, logits.size(-1)), labels.view(-1))
    per_token_loss = per_token_loss.view(labels.size(0), labels.size(1))
    # Loss per model input (multiple templates per sample, but can also contain multiple samples)
    per_example_loss = per_token_loss.sum(dim=1) / labels.ne(-100).sum(dim=1).float()
    # List of losses per sample over the different templates
    per_group_loss = torch.split(per_example_loss, sample_count)

    # Filter out empty groups (where sample_count is 0) this can happen for data distributed training
    # where batches need to be evenly divisible by the number of devices. Thus adding empty samples to the batch.
    non_empty_groups = [losses for losses in per_group_loss if losses.numel() > 0]

    # If all groups are empty, return zero losses
    if not non_empty_groups:
        device = logits.device
        return {
            "distance_loss": torch.tensor(0.0, device=device),
            "variance_loss": torch.tensor(0.0, device=device),
            "sum_loss": torch.tensor(0.0, device=device),
            "max_loss": torch.tensor(0.0, device=device),
        }

    return {
        "distance_loss": torch.stack(
            [torch.abs(losses.max() - losses.min()) for losses in non_empty_groups]
        ).mean(),
        "variance_loss": torch.stack(
            [torch.var(losses, unbiased=False) for losses in non_empty_groups]
        ).mean(),
        "max_loss": torch.stack([losses.max() for losses in non_empty_groups]).mean(),
        "sum_loss": torch.stack([losses.sum() for losses in non_empty_groups]).mean(),
    }


def calculate_single_template_batches_losses(
    loss_per_template: dict[str, torch.Tensor],
    num_tokens_per_template: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    losses = torch.stack(list(loss_per_template.values()))
    num_tokens = sum(num_tokens_per_template.values())
    return {
        "distance_loss": torch.abs(torch.max(losses) - torch.min(losses)),
        "variance_loss": torch.var(losses, unbiased=False),
        "max_loss": torch.max(losses),
        "sum_loss": losses.sum(),
        "loss": losses.mean(),
        "num_tokens": num_tokens,
    }


def calculate_total_metrics(
    running_metrics: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Reduce running metrics to rank 0. Then normalize by total number of tokens.

    Args:
        running_metrics: dict[str, torch.Tensor]: Running metrics collected during training or evaluation.

    Returns:
        total_metrics: dict[str, torch.Tensor]: Aggregated and normalized metrics.
    """

    total_metrics = {}
    for key, value in running_metrics.items():
        if key == "num_tokens":
            # No need to normalize the token count and we already reduced it
            total_metrics[key] = value
            continue

        torch.distributed.reduce(value, dst=0)
        total_metrics[key] = (
            value / running_metrics["num_tokens"]
            if running_metrics["num_tokens"] > 0
            else float("inf")
        )
    return total_metrics


def normalize_per_template_metrics(
    running_metrics_per_template: dict[str, dict[str, torch.Tensor]], prefix: str
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Reduce the per template metrics to rank 0. Then normalize by total number of tokens.

    Also calculate the average normalized metric per dataset.

    Args:
        running_metrics_per_template: dict[str, dict[str, torch.Tensor]]: Running metrics per template collected during training or evaluation.
        prefix: str: Prefix to be used in the normalized metric keys.
    Returns:
        normalized_metrics_per_template: dict[str, torch.Tensor]: Normalized metrics per template.
        metrics_per_dataset: dict[str, torch.Tensor]: Average normalized metrics per dataset.
    """
    normalized_metrics_per_template = {}
    metrics_per_dataset = {}

    def _reduce_and_normalize_metric(metric_key: str):
        metric_value: torch.Tensor = running_metrics_per_template[metric_key][template]
        torch.distributed.reduce(metric_value, dst=0)
        normalized_metric = (
            (metric_value / num_tokens).item() if num_tokens > 0 else float("inf")
        )
        normalized_metrics_per_template[
            f"per_template/{prefix}_{metric_key}_{template}"
        ] = normalized_metric
        dataset_name = template.split("_")[0]
        metrics_per_dataset.setdefault(
            f"per_dataset/{prefix}_{metric_key}_{dataset_name}", []
        ).append(normalized_metric)

    for template, num_tokens in running_metrics_per_template["num_tokens"].items():
        torch.distributed.reduce(num_tokens, dst=0)
        _reduce_and_normalize_metric("em")
        _reduce_and_normalize_metric("loss")
    for dataset_metric_key, dataset_metrics in metrics_per_dataset.items():
        metrics_per_dataset[dataset_metric_key] = sum(dataset_metrics) / len(
            dataset_metrics
        )
    return normalized_metrics_per_template, metrics_per_dataset


def initialize_acc(num_classes: int, device: torch.device) -> Accuracy:
    return Accuracy(
        task="multiclass",
        num_classes=num_classes,
        ignore_index=-100,
        dist_sync_on_step=True,
    ).to(device)
