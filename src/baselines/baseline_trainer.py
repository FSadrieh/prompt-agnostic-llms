import sys
import time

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
        if cfg.batch_mode == "coin" and cfg.template_mode != "majority":
            raise ValueError("Use majority template mode for CoIN")

    def setup(self, cfg: DictConfig) -> None:
        super().setup(cfg)
        if self._compile_scale_grads:
            self._grad_scaler = torch.compile(self._grad_scaler, backend=self._compile_backend)
        if cfg.batch_mode == "coin":
            coin_loss = CoinLoss(self._loss_fn)
            self._loss_fn = coin_loss._coin_loss
            self._ignore_index = coin_loss._instruction_loss_fn.ignore_index
        else:
            self._ignore_index = self._loss_fn.ignore_index

    def _baseline_step(self, batch: dict[str, torch.Tensor]) -> tuple[float, int]:
        batch = batch[0]
        if "templates" in batch:
            batch.pop("templates")
        utils.batch_to_device(batch, self._device)
        attention_mask = batch["attention_mask"]
        seq_len = attention_mask.size(1)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=attention_mask.device)).bool()
        attention_mask = attention_mask[:, None, :] & causal_mask

        with self.activations_handling_ctx:
            outputs = self._model(tokens=batch["tokens"], mask=attention_mask)

        loss: torch.Tensor = self._loss_fn(outputs, batch["labels"])
        current_num_tokens = (batch["labels"] != self._ignore_index).sum()
        current_loss = loss * current_num_tokens
        current_loss.backward()
        return current_loss, current_num_tokens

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
                loss, num_tokens = self._baseline_step(batch)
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

    config.log_config(recipe_name="BaselineTrainer", cfg=cfg)
    recipe = BaselineTrainer(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
