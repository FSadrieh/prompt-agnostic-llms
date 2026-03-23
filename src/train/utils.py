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
    Reduce running metrics to rank 0.

    Loss-like metrics are normalized by total number of tokens.
    Gradient geometry metrics (keys prefixed with "grad/") are normalized by
    the number of gradient metric evaluations.

    Args:
        running_metrics: dict[str, torch.Tensor]: Running metrics collected during training or evaluation.

    Returns:
        total_metrics: dict[str, torch.Tensor]: Aggregated and normalized metrics.
    """

    total_metrics = {}
    if "grad_metrics_count" in running_metrics:
        torch.distributed.reduce(running_metrics["grad_metrics_count"], dst=0)
    for key, value in running_metrics.items():
        if key == "num_tokens":
            # No need to normalize the token count and we already reduced it
            total_metrics[key] = value
            continue
        if key == "grad_metrics_count":
            # Counter used for normalization of grad/* metrics
            total_metrics[key] = value
            continue

        torch.distributed.reduce(value, dst=0)
        if key.startswith("grad/"):
            grad_metrics_count = running_metrics.get(
                "grad_metrics_count", torch.tensor(0.0, device=value.device)
            )
            total_metrics[key] = (
                value / grad_metrics_count if grad_metrics_count > 0 else float("inf")
            )
        else:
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
        dataset_name = template.split(";")[0]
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
