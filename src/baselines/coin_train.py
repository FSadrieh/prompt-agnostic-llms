import torch
import torch.nn.functional as f

from src.train.prob_utils import cosine_sim_matrix


class CoinLoss:
    def __init__(self, instruction_loss_fn):
        self.temperature = 0.05
        self.contrastive_loss_ratio = 1000.0
        self._instruction_loss_fn = instruction_loss_fn

    def _coin_loss(self, hidden_states: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        running_instruction_loss = torch.tensor(0.0, device=hidden_states.device)
        running_contrastive_loss = torch.tensor(0.0, device=hidden_states.device)
        batches_hidden_states = hidden_states.split(4, dim=0)
        batches_labels = labels.split(4, dim=0)
        num_batches = len(batches_hidden_states)
        for batch_hidden_states, batch_labels in zip(batches_hidden_states, batches_labels):
            original_hidden_states, paraphrased_hidden_states = batch_hidden_states.chunk(2, dim=0)
            pooled_original_hidden_states = original_hidden_states[
                torch.arange(original_hidden_states.size(0), device=original_hidden_states.device), -1
            ]
            pooled_paraphrased_hidden_states = paraphrased_hidden_states[
                torch.arange(paraphrased_hidden_states.size(0), device=paraphrased_hidden_states.device), -1
            ]
            contrastive_loss = self._contrastive_loss(pooled_original_hidden_states, pooled_paraphrased_hidden_states)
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
