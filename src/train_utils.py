import debugpy
import torch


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
# The mean loss is the mean of the losses for a sample
# We should see a correlation between the distance and variance loss, as a higher distance should lead to a higher variance
# Also the sum and mean loss should be correlated, as a higher sum should lead to a higher mean


def calculate_custom_losses(
    custom_loss, logits, labels, sample_count
) -> dict[str, torch.Tensor]:
    per_token_loss = custom_loss(logits.view(-1, logits.size(-1)), labels.view(-1))
    total_mean_loss = per_token_loss.sum() / labels.ne(-100).sum().float()
    per_token_loss = per_token_loss.view(labels.size(0), labels.size(1))
    per_example_loss = per_token_loss.sum(dim=1) / labels.ne(-100).sum(dim=1).float()
    per_group_loss = torch.split(per_example_loss, sample_count)
    return {
        "distance": torch.Tensor(
            sum(torch.abs(max(losses) - min(losses)) for losses in per_group_loss)
            / len(per_group_loss)
        ),
        "variance": torch.Tensor(
            sum(torch.var(losses, unbiased=False) for losses in per_group_loss)
            / len(per_group_loss)
        ),
        "sum": torch.Tensor(
            sum(losses.sum() for losses in per_group_loss) / len(per_group_loss)
        ),
        "mean": torch.Tensor(total_mean_loss),
    }


def log_metrics_over_epoch(
    new_metrics: dict[str, torch.Tensor],
    running_metrics: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    for key, value in new_metrics.items():
        if key not in running_metrics:
            running_metrics[key] = torch.tensor(0.0, device=device)
        if key == "current_num_tokens":
            running_metrics[key] += value
        else:
            running_metrics[key] += (
                value.detach().float() * new_metrics["current_num_tokens"]
            )

    return running_metrics


def calculate_total_metrics(
    metrics: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    total_metrics = {}
    for key, value in metrics.items():
        if key == "current_num_tokens":
            total_metrics[key] = value
            continue
        total_metrics[key] = (
            value / metrics["current_num_tokens"]
            if metrics["current_num_tokens"] > 0
            else float("inf")
        )
    return total_metrics
