import sys
import time
from itertools import islice

import torch
from omegaconf import DictConfig
from torchtune import config, training, utils
from torchtune.training.lr_schedulers import get_lr
from tqdm import tqdm

from custom_full_finetune_distributed import FullFinetuneRecipeDistributed
from src.baselines.coin_train import CoinLoss
from src.train.models import merge_model_config


class BaselineTrainer(FullFinetuneRecipeDistributed):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._grad_scaler = training.scale_grads_
        self._clip_grad_norm = cfg.get("clip_grad_norm", None)

    def setup(self, cfg: DictConfig) -> None:
        super().setup(cfg)
        if self._compile_scale_grads:
            self._grad_scaler = torch.compile(self._grad_scaler, backend=self._compile_backend)
        self._loss_train_fn = self.make_loss_fn(cfg.batch_mode)

        self._ce_loss_factor = cfg.ppcl.ce_loss_factor
        self._js_loss_factor = cfg.ppcl.js_loss_factor
        if cfg.batch_mode == "ppcl":
            self._step_fn = self._ppcl_step
        else:
            self._step_fn = self._baseline_step

    def make_loss_fn(self, batch_mode: str) -> torch.nn.Module:
        def loss_fn(outputs: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return self._loss_fn(outputs, labels), {}

        def coin_loss_fn(outputs: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return self.coin_loss._coin_loss(outputs, labels)

        if batch_mode == "coin":
            self.coin_loss = CoinLoss(self._loss_fn)
            return coin_loss_fn
        return loss_fn

    def _model_forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, torch.Tensor]]:
        if "templates" in batch:
            batch.pop("templates")
        utils.batch_to_device(batch, self._device)
        attention_mask = batch["attention_mask"]
        seq_len = attention_mask.size(1)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=attention_mask.device)).bool()
        attention_mask = attention_mask[:, None, :] & causal_mask

        with self.activations_handling_ctx:
            outputs = self._model(tokens=batch["tokens"], mask=attention_mask)
        loss, log_losses = self._loss_train_fn(outputs, batch["labels"])
        current_num_tokens = (batch["labels"] != self._ignore_index).sum()
        current_loss = loss * current_num_tokens
        log_losses = {key: value * current_num_tokens for key, value in log_losses.items()}
        return outputs, current_loss, current_num_tokens, log_losses

    def _baseline_step(self, batch: tuple[dict[str, torch.Tensor]]) -> tuple[float, int, dict[str, torch.Tensor]]:
        _, current_loss, current_num_tokens, log_losses = self._model_forward(batch[0])
        current_loss.backward()
        return current_loss, current_num_tokens, log_losses

    @staticmethod
    def _js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(p.dtype).tiny
        p = p.clamp_min(eps)
        q = q.clamp_min(eps)
        m = (0.5 * (p + q)).clamp_min(eps)
        kl_pm = (p * (p.log() - m.log())).sum()
        kl_qm = (q * (q.log() - m.log())).sum()
        return 0.5 * (kl_pm + kl_qm)

    def _ppcl_step(self, batches: list[dict[str, torch.Tensor]]) -> tuple[float, int, dict[str, torch.Tensor]]:
        total_instruction_loss = torch.tensor(0.0, device=self._device)
        total_num_tokens = 0
        avg_probs_per_template = []

        for batch in batches:
            outputs, instruction_loss, current_num_tokens, _ = self._model_forward(batch)
            total_instruction_loss += instruction_loss
            total_num_tokens += current_num_tokens

            mask = batch["labels"] != self._ignore_index
            answer_outputs = outputs.view(-1, outputs.size(-1))[mask.view(-1)]

            answer_logits: torch.Tensor = self._model_module.output(answer_outputs)
            answer_probs = torch.softmax(answer_logits, dim=-1)

            answer_lenghts = mask.sum(dim=1)
            batch_indices = torch.repeat_interleave(torch.arange(mask.size(0), device=mask.device), answer_lenghts)

            per_example_probs = torch.zeros(
                mask.size(0), answer_logits.size(-1), device=outputs.device, dtype=answer_probs.dtype
            )
            per_example_probs.scatter_add_(0, batch_indices.unsqueeze(-1).expand_as(answer_probs), answer_probs)
            per_example_probs /= answer_lenghts.unsqueeze(-1).float()

            avg_probs_per_template.append(per_example_probs)

        num_templates = len(avg_probs_per_template)
        js_total = torch.tensor(0.0, device=self._device)
        num_pairs = 0
        for i in range(num_templates):
            for j in range(i + 1, num_templates):
                for b in range(avg_probs_per_template[i].size(0)):
                    js_total += self._js_divergence(avg_probs_per_template[i][b], avg_probs_per_template[j][b])
                    num_pairs += 1
        js_loss = (js_total / num_pairs if num_pairs > 0 else js_total) * total_num_tokens * self._js_loss_factor

        total_instruction_loss *= self._ce_loss_factor

        current_loss = total_instruction_loss + js_loss
        current_loss.backward()
        return (
            current_loss,
            total_num_tokens,
            {"instruction_loss": total_instruction_loss.detach(), "js_loss": js_loss.detach()},
        )

    def get_running_loss(self) -> dict[str, torch.Tensor]:
        if self._batch_mode == "ppcl":
            return {
                "instruction_loss": torch.tensor(0.0, device=self._device),
                "js_loss": torch.tensor(0.0, device=self._device),
            }
        if self._batch_mode == "coin":
            return {
                "instruction_loss": torch.tensor(0.0, device=self._device),
                "contrastive_loss": torch.tensor(0.0, device=self._device),
            }
        return {}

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
        running_log_losses = self.get_running_loss()

        if self._run_test:
            self.validate("test", test_on_val_data=self.test_on_val_data, full_dataset=True)
            return

        self._profiler.start()

        # When resuming, skip epochs already completed and fast-forward within the current epoch.
        # batches_to_skip is always a multiple of gradient_accumulation_steps so gradient
        # accumulation alignment is preserved after the islice skip.
        start_epoch = self.global_step // self._steps_per_epoch if self._steps_per_epoch > 0 else 0
        batches_to_skip_in_first_epoch = (
            (self.global_step % self._steps_per_epoch) * self._gradient_accumulation_steps if self._steps_per_epoch > 0 else 0
        )

        for curr_epoch in range(start_epoch, self.total_epochs):
            pbar = tqdm(total=self._steps_per_epoch, disable=not self._is_rank_zero)
            batches_to_skip = batches_to_skip_in_first_epoch if curr_epoch == start_epoch else 0
            for idx, batch in enumerate(islice(self._dataloader, batches_to_skip, None)):
                loss, num_tokens, log_losses = self._step_fn(batch)
                running_loss += loss
                running_num_tokens += num_tokens
                for key in log_losses:
                    running_log_losses[key] += log_losses[key]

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

                    # Prepare log_losses for logging
                    log_losses_to_log = {}
                    for key, value in running_log_losses.items():
                        torch.distributed.all_reduce(value)
                        log_losses_to_log[key] = value / running_num_tokens

                    if self._is_rank_zero:
                        time_per_step = time.perf_counter() - t0
                        log_dict = {
                            "loss": loss_to_log,
                            "lr": get_lr(self._optimizer),
                            "tokens_per_second_per_gpu": num_tokens / (time_per_step * self.world_size),
                        }
                        log_dict.update(log_losses_to_log)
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
                        self._checkpointer.save_training_state(self._optimizer, self.global_step, self._is_rank_zero)
                        self.validate("val")

                    running_loss = 0
                    running_num_tokens = 0
                    running_log_losses = self.get_running_loss()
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
            self._checkpointer.save_training_state(self._optimizer, self.global_step, self._is_rank_zero)
            self.validate("val")

        self._profiler.stop()

        if self._run_test_after_training:
            checkpoint_dict = self._checkpointer.prepare_for_post_training_test()
            self._model_module.load_state_dict(checkpoint_dict[training.MODEL_KEY])
            self.validate("test", test_on_val_data=False, full_dataset=True)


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

    config.log_config(recipe_name="BaselineTrainer", cfg=cfg)
    recipe = BaselineTrainer(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
