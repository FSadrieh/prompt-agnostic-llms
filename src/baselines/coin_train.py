import sys
import time

import torch
import torch.nn.functional as f
from omegaconf import DictConfig
from torchtune import config, training, utils
from torchtune.training.lr_schedulers import get_lr
from tqdm import tqdm

from custom_full_finetune_distributed import FullFinetuneRecipeDistributed
from src.train.models import merge_model_config


class CoinTrainer(FullFinetuneRecipeDistributed):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._coin_mode = True
        self.temperature = 0.05
        self.contrastive_loss_ratio = 1000.0
        self._grad_scaler = training.scale_grads_
        self._clip_grad_norm = cfg.get("clip_grad_norm", None)

    def setup(self, cfg: DictConfig) -> None:
        super().setup(cfg)
        if self._compile_scale_grads:
            self._grad_scaler = torch.compile(self._grad_scaler, backend=self._compile_backend)

    def _coin_step(self, batch: dict[str, torch.Tensor]) -> tuple[float, int]:
        utils.batch_to_device(batch, self._device)
        attention_mask = batch["attention_mask"]
        seq_len = attention_mask.size(1)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=attention_mask.device)).bool()
        attention_mask = attention_mask[:, None, :] & causal_mask

        with self.activations_handling_ctx:
            hidden_states = self._model(tokens=batch["tokens"], mask=attention_mask)

        loss = self._coin_loss(hidden_states, batch["labels"])
        current_num_tokens = (batch["labels"] != self._loss_fn.ignore_index).sum()
        current_loss = loss * current_num_tokens
        current_loss.backward()
        return current_loss, current_num_tokens

    def _coin_loss(self, hidden_states: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=hidden_states.device)
        batches_hidden_states = hidden_states.split(4, dim=0)
        batches_labels = labels.split(4, dim=0)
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

            instruction_loss = self._loss_fn(batch_hidden_states, batch_labels)
            loss += instruction_loss + self.scale_contrastive_loss(
                instruction_loss, contrastive_loss, self.contrastive_loss_ratio
            )

        return loss

    def _contrastive_loss(self, original_instruction_inputs, paraphrased_instruction_inputs):
        batch_size = original_instruction_inputs.size(0)
        labels = torch.arange(batch_size).to(original_instruction_inputs.device)

        original_to_paraphrased_sim = (
            f.cosine_similarity(original_instruction_inputs.unsqueeze(1), paraphrased_instruction_inputs.unsqueeze(0), dim=2)
            / self.temperature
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

    def train(self) -> None:
        """
        The core training loop.
        """
        # clean up before training begins
        training.cleanup_before_training()

        # zero out the gradients before starting training
        self._optimizer.zero_grad()

        t0 = time.perf_counter()
        running_loss = 0
        running_num_tokens = 0

        self._profiler.start()
        for curr_epoch in range(self.total_epochs):
            pbar = tqdm(total=self._steps_per_epoch, disable=not self._is_rank_zero)
            for idx, batch in enumerate(self._dataloader):
                loss, num_tokens = self._coin_step(batch)
                running_loss += loss
                running_num_tokens += num_tokens

                if (idx + 1) % self._gradient_accumulation_steps == 0:
                    # Get total number of tokens across all ranks to normalize gradients
                    torch.distributed.all_reduce(running_num_tokens)
                    # This will ensure that the logged loss matches what we're optimizing
                    torch.distributed.all_reduce(running_loss)

                    # Manually scale the gradients from unnormalized loss by total # of tokens
                    self._grad_scaler(
                        list(self._model.parameters()),
                        self.world_size / running_num_tokens,
                    )

                    if self._clip_grad_norm is not None:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self._model.parameters(),
                            max_norm=float(self._clip_grad_norm),
                        )
                    self._optimizer.step()
                    self._optimizer.zero_grad(set_to_none=True)
                    # Update the number of steps when the weights are updated
                    self.global_step += 1

                    # Step the learning rate scheduler
                    if self._lr_scheduler is not None:
                        self._lr_scheduler.step()

                    loss_to_log = running_loss.detach().item() / running_num_tokens
                    pbar.update(1)
                    pbar.set_description(f"{curr_epoch + 1}|{self.global_step}|Loss: {loss_to_log}")

                    if self._is_rank_zero:
                        time_per_step = time.perf_counter() - t0
                        log_dict = {
                            "loss": loss_to_log,
                            "lr": get_lr(self._optimizer),
                            "tokens_per_second_per_gpu": num_tokens / (time_per_step * self.world_size),
                        }
                        if self._log_peak_memory_stats:
                            log_dict.update(training.get_memory_stats(device=self._device))
                        if self._clip_grad_norm is not None:
                            log_dict.update({"grad_norm": grad_norm})
                        self._metric_logger.log_dict(
                            log_dict,
                            step=self.global_step,
                        )

                    # Step profiler
                    # Note that this is called within gradient accumulation block, hence
                    # will include multiple forward / backward passes if gradient accumulation > 1
                    self._profiler.step()

                    # Run validation after gradient update
                    if self._run_val_every_n_steps is not None and self.global_step % self._run_val_every_n_steps == 0:
                        pbar.refresh()
                        self._checkpointer.save_checkpoint(
                            self._model_module,
                            self._optimizer,
                            self._dataloader.state_dict(),
                            curr_epoch,
                            self.global_step,
                            self._adapter_config,
                        )
                        self.validate("val")
                        if self._overlapping_val:
                            self.validate("overlapping_val")

                    running_loss = 0
                    running_num_tokens = 0
                    t0 = time.perf_counter()

                if ((idx + 1) // self._gradient_accumulation_steps) == self.max_steps_per_epoch:
                    break

            self._checkpointer.save_checkpoint(
                self._model_module,
                self._optimizer,
                self._dataloader.state_dict(),
                curr_epoch,
                self.global_step,
                self._adapter_config,
            )

        self._profiler.stop()

        if self._run_test_after_training:
            checkpoint_dict = self._checkpointer.prepare_for_post_training_test()
            self._model_module.load_state_dict(checkpoint_dict[training.MODEL_KEY])
            self.validate("test", test_on_val_data=self.test_on_val_data)


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
        - Model-specific overrides are applied from models.py based on model_name
    """
    assert (
        cfg.get("model_name") is not None
    ), "model_name must be specified in the config to merge model-specific configurations."
    cfg = merge_model_config(cfg)

    config.log_config(recipe_name="CoinTrainer", cfg=cfg)
    recipe = CoinTrainer(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
