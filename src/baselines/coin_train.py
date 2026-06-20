import torch
import torch.nn.functional as f

from src.train.prob_utils import cosine_sim_matrix, last_prompt_token_idx


class CoinLoss:
    def __init__(
        self,
        instruction_loss_fn,
        ignore_index: int = -100,
        pool_mode: str = "lm",
        temperature: float = 0.05,
        contrastive_loss_ratio: float = 1000.0,
    ):
        """Args:
        pool_mode: which hidden-state position the contrastive loss pools.
            - "lm":  last real token (prompt+answer+eos), the original CoIN behaviour.
            - "gen": last prompt token (just before the answer starts), matching the gen-mode
                     margin metric in metrics.py / pool_hidden_states.
            - "both": average of the contrastive losses computed at both positions.
        """
        assert pool_mode in ("lm", "gen", "both"), f"Unknown pool_mode {pool_mode}"
        self.temperature = temperature
        self.contrastive_loss_ratio = contrastive_loss_ratio
        self._instruction_loss_fn = instruction_loss_fn
        self._ignore_index = ignore_index
        self._pool_modes = ["lm", "gen"] if pool_mode == "both" else [pool_mode]

    def _pool_hidden(self, hidden_states: torch.Tensor, labels: torch.Tensor, mode: str) -> torch.Tensor:
        """Pool one hidden-state vector per row. Data is left-padded, so the last sequence position is the
        last real token (lm); the first non-ignore label is the last prompt token (gen)."""
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        if mode == "gen":
            idx = last_prompt_token_idx(labels, self._ignore_index)
        else:  # lm
            idx = torch.full((hidden_states.size(0),), hidden_states.size(1) - 1, device=hidden_states.device)
        return hidden_states[batch_idx, idx]

    def _coin_loss(self, hidden_states: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        running_instruction_loss = torch.tensor(0.0, device=hidden_states.device)
        running_contrastive_loss = torch.tensor(0.0, device=hidden_states.device)
        batches_hidden_states = hidden_states.split(4, dim=0)
        batches_labels = labels.split(4, dim=0)
        num_batches = len(batches_hidden_states)
        for batch_hidden_states, batch_labels in zip(batches_hidden_states, batches_labels):
            original_hidden_states, paraphrased_hidden_states = batch_hidden_states.chunk(2, dim=0)
            original_labels, paraphrased_labels = batch_labels.chunk(2, dim=0)
            contrastive_loss = torch.tensor(0.0, device=hidden_states.device)
            for mode in self._pool_modes:
                pooled_original_hidden_states = self._pool_hidden(original_hidden_states, original_labels, mode)
                pooled_paraphrased_hidden_states = self._pool_hidden(paraphrased_hidden_states, paraphrased_labels, mode)
                contrastive_loss = contrastive_loss + self._contrastive_loss(
                    pooled_original_hidden_states, pooled_paraphrased_hidden_states
                )
            contrastive_loss = contrastive_loss / len(self._pool_modes)
            contrastive_loss *= self.contrastive_loss_ratio

            instruction_loss = self._instruction_loss_fn(batch_hidden_states, batch_labels)

            running_instruction_loss += instruction_loss
            running_contrastive_loss += self.scale_contrastive_loss(
                instruction_loss, contrastive_loss, self.contrastive_loss_ratio
            )

        full_instruction_loss = running_instruction_loss / num_batches
        full_contrastive_loss = running_contrastive_loss / num_batches
        loss = full_instruction_loss + full_contrastive_loss

        return {
            "loss": loss,
            "instruction_loss": full_instruction_loss.detach(),
            "contrastive_loss": full_contrastive_loss.detach(),
        }

    def _contrastive_loss(self, original_instruction_inputs, paraphrased_instruction_inputs):
        batch_size = original_instruction_inputs.size(0)
        labels = torch.arange(batch_size).to(original_instruction_inputs.device)

        original_to_paraphrased_sim = (
            cosine_sim_matrix(original_instruction_inputs, paraphrased_instruction_inputs) / self.temperature
        )
        paraphrased_to_original_sim = original_to_paraphrased_sim.T

        ori_to_para_loss = f.cross_entropy(original_to_paraphrased_sim, labels)
        para_to_ori_loss = f.cross_entropy(paraphrased_to_original_sim, labels)

        loss = (ori_to_para_loss + para_to_ori_loss) / 2

        return loss

    def scale_contrastive_loss(self, generation_loss, contrastive_loss, max_scale_ratio):
        if contrastive_loss != 0 and contrastive_loss > generation_loss:
            new_contrastive_loss = contrastive_loss * (
                min(max_scale_ratio, generation_loss.detach() / contrastive_loss.detach())
            )
        else:
            new_contrastive_loss = contrastive_loss
        return new_contrastive_loss
