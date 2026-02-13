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
    metrics_per_template: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    losses = torch.stack(
        [template_metric["loss"] for template_metric in metrics_per_template]
    )
    num_tokens = sum(
        template_metric["num_tokens"] for template_metric in metrics_per_template
    )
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


def normalize_per_dataset_loss(
    loss_per_dataset: dict[str, torch.Tensor],
    tokens_per_dataset: dict[str, int],
) -> dict[str, torch.Tensor]:
    """
    Reduce the per dataset loss to rank 0. Then normalize by total number of tokens.

    Args:
        loss_per_dataset: dict[str, torch.Tensor]: Running loss metrics collected during training or evaluation.
        tokens_per_dataset: dict[str, float]: A dictionary mapping dataset names to the number of tokens processed for that dataset.
    Returns:
        loss_per_dataset: dict[str, torch.Tensor]: Normalized loss metrics per dataset.
    """
    normalized_loss_per_dataset = {}
    for dataset, loss in loss_per_dataset.items():
        torch.distributed.reduce(tokens_per_dataset[dataset], dst=0)
        torch.distributed.reduce(loss, dst=0)
        normalized_loss_per_dataset[dataset] = (
            loss / tokens_per_dataset[dataset]
            if tokens_per_dataset[dataset] > 0
            else float("inf")
        )
    return normalized_loss_per_dataset


def initialize_acc(num_classes: int, device: torch.device) -> Accuracy:
    return Accuracy(
        task="multiclass",
        num_classes=num_classes,
        ignore_index=-100,
        dist_sync_on_step=True,
    ).to(device)
