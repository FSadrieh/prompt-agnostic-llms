import torch
import torch.nn.functional as f


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(p.dtype).tiny
    p, q = p.clamp_min(eps), q.clamp_min(eps)
    m = (0.5 * (p + q)).clamp_min(eps)
    return 0.5 * ((p * (p.log() - m.log())).sum() + (q * (q.log() - m.log())).sum())


def per_example_avg_probs(answer_logits_flat: torch.Tensor, answer_lengths: torch.Tensor, B: int) -> torch.Tensor:
    """Average softmax distribution over answer-token positions per example.

    Args:
        answer_logits_flat: [N_answer_tokens, V] — logits at answer positions only
        answer_lengths: [B] — number of answer tokens per example
        B: batch size

    Returns:
        [B, V] per-example average probability distribution
    """
    V = answer_logits_flat.size(-1)
    answer_probs = torch.softmax(answer_logits_flat, dim=-1)
    indices = torch.repeat_interleave(torch.arange(B, device=answer_logits_flat.device), answer_lengths)
    per_example = torch.zeros(B, V, device=answer_logits_flat.device, dtype=answer_probs.dtype)
    per_example.scatter_add_(0, indices.unsqueeze(-1).expand_as(answer_probs), answer_probs)
    per_example /= answer_lengths.float().unsqueeze(-1).clamp_min(1.0)
    return per_example


def last_prompt_token_idx(labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Index of the last prompt token (just before the answer starts) per example. [B, L] -> [B]"""
    return (labels != ignore_index).float().argmax(dim=1).clamp_min(0)


def pool_hidden_states(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool per-example hidden states from a teacher-forced (prompt+label, right-padded) forward pass.

    Args:
        hidden_states: [B, L, H] — last-layer hidden states (pre output-projection)
        attention_mask: [B, L] — 1 for real tokens, 0 for padding
        labels: [B, L] — `ignore_index` for prompt/padding positions, token id for answer positions
        ignore_index: the label value used to mask out non-answer positions

    Returns:
        pooled_lm: [B, H] — hidden state at the last real token (prompt+answer+eos), the position CoIN's
            contrastive loss pools.
        pooled_gen: [B, H] — hidden state at the last prompt token (just before the answer starts). Thanks to
            causal attention this is identical to what a forward pass over the prompt alone would produce.
    """
    batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
    last_token_idx = (attention_mask.sum(dim=1) - 1).clamp_min(0)
    last_prompt_idx = last_prompt_token_idx(labels, ignore_index)
    pooled_lm = hidden_states[batch_idx, last_token_idx].detach()
    pooled_gen = hidden_states[batch_idx, last_prompt_idx].detach()
    return pooled_lm, pooled_gen


def pool_logits_gen(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Softmax distribution at the last prompt token position (pre-generation distribution), from a
    teacher-forced forward pass. Thanks to causal attention this matches the first-step distribution a
    generation call over the prompt alone would produce.

    Args:
        logits: [B, L, V] — output logits
        labels: [B, L] — `ignore_index` for prompt/padding positions, token id for answer positions
        ignore_index: the label value used to mask out non-answer positions

    Returns:
        [B, V] per-example probability distribution
    """
    batch_idx = torch.arange(logits.size(0), device=logits.device)
    last_prompt_idx = last_prompt_token_idx(labels, ignore_index)
    return torch.softmax(logits[batch_idx, last_prompt_idx].detach().float(), dim=-1)


def cosine_sim_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine similarity matrix between rows of a and b. Input: [B, H], [B, H] -> [B, B]."""
    return f.normalize(a, dim=1) @ f.normalize(b, dim=1).T


def pairwise_cosine_sim_per_example(hidden_states_list: list[torch.Tensor]) -> torch.Tensor:
    """Mean pairwise cosine similarity across templates, per example. Input: list of [B, H] CPU tensors."""
    n = len(hidden_states_list)
    B = hidden_states_list[0].size(0)
    sim_sum = torch.zeros(B)
    n_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            sim_sum += f.cosine_similarity(hidden_states_list[i], hidden_states_list[j], dim=1)
            n_pairs += 1
    return sim_sum / n_pairs if n_pairs > 0 else sim_sum


def pairwise_cosine_margin_per_example(hidden_states_list: list[torch.Tensor]) -> torch.Tensor:
    """Mean pairwise contrastive margin across templates, per example.

    For each template pair (i, j), the margin is the same-example cosine similarity minus the mean
    cosine similarity to all other examples in the batch (in-batch negatives). Input: list of [B, H] CPU tensors.
    """
    n = len(hidden_states_list)
    B = hidden_states_list[0].size(0)
    margin_sum = torch.zeros(B)
    n_pairs = 0
    if B < 2:
        return margin_sum
    for i in range(n):
        for j in range(i + 1, n):
            sim_matrix = cosine_sim_matrix(hidden_states_list[i], hidden_states_list[j])
            positive = sim_matrix.diagonal()
            negative_mean = (sim_matrix.sum(dim=1) - positive) / (B - 1)
            margin_sum += positive - negative_mean
            n_pairs += 1
    return margin_sum / n_pairs if n_pairs > 0 else margin_sum
