# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import time
from typing import Any, Optional, Union
from warnings import warn

import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import destroy_process_group, init_process_group
from torch.optim import Optimizer

from torchtune import config, modules, training, utils
from torchtune.modules.embedding_utils import resize_token_embeddings
from torchtune.modules.loss import SFTLoss
from torchtune.recipe_interfaces import FTRecipeInterface
from torchtune.training import (
    PROFILER_KEY,
    VALID_BACKENDS_FOR_MEMORY_STATS,
    DummyProfiler,
)
from torchtune.training.activations import apply_selective_activation_checkpointing
from torchtune.training.checkpointing._checkpoint_client import (
    CheckpointClient,
    TrainingProgress,
)
from torchtune.training.lr_schedulers import get_lr
from torchtune.training.quantization import convert_to_float8_training
from tqdm import tqdm
from glob import glob

import wandb
from src.data.load_data import DataLoader
from src.generation.generate import InferenceRecipe
from src.train.utils import (
    calculate_single_template_batches_losses,
    calculate_total_metrics,
    wait_for_debugger,
    normalize_per_template_metrics,
    initialize_acc,
)
from src.train.models import Model
from src.train.gradient import GradientHelper
from src.train.metrics import Metrics


class FullFinetuneRecipeDistributed(FTRecipeInterface):
    """
    Full finetuning recipe for dense transformer-based LLMs such as Llama2. This recipe supports
    distributed training and can be run on a single node (1 to 8 GPUs).
    Args:
        cfg (DictConfig): OmegaConf object parsed from yaml file
    # TODO: More informative docstring
    """

    def __init__(self, cfg: DictConfig) -> None:
        # ==================== DEVICE & DTYPE SETUP ====================
        device_type = cfg.device
        self._device = utils.get_device(device=device_type)
        self._dtype = training.get_dtype(cfg.dtype, device=self._device)

        if self._dtype == torch.float16:
            raise ValueError(
                "full fp16 training is not supported with this recipe. Please use bf16 or fp32 instead."
            )

        # ==================== DISTRIBUTED TRAINING SETUP ====================
        # Set up the backend for distributed training (NCCL, GLOO, etc.)
        self.distributed_backend = "nccl" if device_type == "cuda" else "gloo"
        init_process_group(self.distributed_backend)
        self.world_size, self.rank = utils.get_world_size_and_rank()

        self._is_rank_zero = self.rank == 0
        if cfg.debug:
            wait_for_debugger(self._is_rank_zero)

        # ==================== DATA ARGUMENTS ====================
        self._data_location = os.path.join(cfg.project_dir, "data")
        self._dataset_name = cfg.dataset_name

        # ==================== LOGGING CONFIGURATION ====================
        self._log_every_n_steps = cfg.get("log_every_n_steps", 1)
        self._log_peak_memory_stats = cfg.get("log_peak_memory_stats", False)
        self._logger = utils.get_logger(cfg.log_level)
        if (
            self._log_peak_memory_stats
            and self._device.type not in VALID_BACKENDS_FOR_MEMORY_STATS
        ):
            self._logger.info(
                f"log_peak_memory_stats was set to True; however, training device is not in {VALID_BACKENDS_FOR_MEMORY_STATS}."
                "Setting log_peak_memory_stats=False."
            )
            self._log_peak_memory_stats = False

        self.generator = InferenceRecipe(
            cfg=cfg,
            device=self._device,
            dtype=self._dtype,
            seed=self.seed,
        )

        self.gradient_helper = GradientHelper(
            cfg.gradient_aggregation_type, cfg.shard_size
        )

        self.metrics = Metrics(cfg)
        self.model_helper = Model(cfg)
        self.dataloader = DataLoader(cfg)

        # ==================== TRAINING CONFIGURATION ====================
        # Note we have removed optimizer_in_bwd support for this recipe
        self._resume_from_checkpoint = cfg.resume_from_checkpoint
        self._gradient_accumulation_steps = cfg.gradient_accumulation_steps
        self._clip_grad_norm = cfg.get("clip_grad_norm", None)
        self._checkpoint_client = CheckpointClient(cfg)
        self._enable_fp8_training = cfg.get("enable_fp8_training", False)
        self._fp8_recipe_name = cfg.get("fp8_recipe_name", None)
        self._run_val_every_n_steps = cfg.get("run_val_every_n_steps", None)
        self._eval_batches = cfg.get("eval_batches", 0)
        self._run_test = cfg.get("run_test", False)
        self._test_on_val_data = cfg.test_on_val_data
        self._max_steps_per_epoch = cfg.max_steps_per_epoch

        # ==================== TRAINING STATE INITIALIZATION ====================
        # These are public properties which are updated by the checkpoint loader
        # when ``resume_from_checkpoint`` is `True` or validated in tests
        self.seed = training.set_seed(
            seed=cfg.seed, debug_mode=cfg.get("cudnn_deterministic_mode", None)
        )
        self.epochs_run = 0
        self.total_epochs = cfg.epochs
        self.global_step = 0

    def setup(self, cfg: DictConfig) -> None:
        """
        Setup the recipe. This includes training state (if resume_from_checkpoint is True),
        model, tokenizer, loss, optimizer, lr scheduler, sampler, and dataloader.
        """
        # ==================== LOSS FUNCTION SETUP ====================
        self._loss_fn = config.instantiate(cfg.loss)
        if isinstance(self._loss_fn, SFTLoss):
            self._loss_fn.set_model_output(self._model_module)

        if self._compile_loss:
            training.compile_loss(self._loss_fn, verbose=self._is_rank_zero)

        utils.log_rank_zero(self._logger, "Loss is initialized.")

        # Setup lr scheduler
        self._lr_scheduler = self._setup_lr_scheduler(
            cfg_lr_scheduler=cfg.get("lr_scheduler", None),
            num_training_steps=self.total_epochs * self.dataloader.steps_per_epoch,
            last_epoch=self.global_step - 1,
        )

        # Set up profiler, returns DummyProfiler (nullcontext object with no-op `step` method)
        # if cfg is missing profiler key or if `cfg.profiler.enabled = False`
        self._profiler = self._setup_profiler(cfg.get(PROFILER_KEY, None))

        self.global_step = self.epochs_run * self.dataloader.steps_per_epoch

    def _step(
        self,
        template_grouped_batches: list[dict[str, torch.Tensor]],
        batch_idx: int,
    ):
        """
        For single template batches we compute gradients and metrics per template,
        by doing the forward and backward pass for each template sequentially.
        """
        for single_template_batch in template_grouped_batches:
            templates = single_template_batch.pop("templates", None)
            utils.batch_to_device(single_template_batch, self._device)
            labels = single_template_batch["labels"]
            # Calculate the number of unmasked tokens in the current batch
            current_num_tokens = (labels != self._loss_fn.ignore_index).sum()
            loss, logits = self._loss_step(single_template_batch)

            # Loss is normalized by default so we multiply by the number of tokens
            # We want to achieve a token weighted mean accross templates and batches
            # We divide later by the total number of tokens
            current_loss = loss * current_num_tokens
            current_loss.backward()
            self.metrics.log_step_metrics(loss, logits)

        self.metrics.log_big_batch_metrics()

    def validate(
        self,
        is_test: bool = False,
    ):
        """
        Run validation loop and return average validation loss.

        The validation loop includes teacher forcing loss and gradient computation; and generation.
        """

        self._model.eval()  # TODO: is this correct
        self.metrics.reset_validation_metrics()
        for batch_idx, template_grouped_batches in tqdm(
            enumerate(self.dataloader.eval_dataloader),
            disable=not self._is_rank_zero,
            desc="Validating" if not is_test else "Testing",
            total=(
                self._eval_batches
                if self._eval_batches > 0
                else len(self.dataloader.eval_dataloader)
            ),
        ):
            if batch_idx >= self._eval_batches and self._eval_batches > 0:
                break

            self._step(
                template_grouped_batches=template_grouped_batches,
                batch_idx=batch_idx,
            )
            self.metrics.log_validation_step(batch_idx)

        self.metrics.finalize_validation()
        self._model.train()

    def train(self) -> None:
        """
        The core training loop.
        """
        # clean up before training begins
        training.cleanup_before_training()

        # zero out the gradients before starting training
        self._optimizer.zero_grad()

        # Initialize tokens count and running loss (for grad accumulation)
        t0 = time.perf_counter()

        # Initialize grads storage

        self._profiler.start()

        if self._run_test:
            self.validate(is_test=True)
            self._profiler.stop()
            return

        # Validate before training starts
        if self._run_val_every_n_steps is not None:
            self.validate()

        self.metrics.reset_train_metrics()

        # self.epochs_run should be non-zero when we're resuming from a checkpoint
        for curr_epoch in range(self.epochs_run, self.total_epochs):
            pbar = tqdm(
                total=self.dataloader.steps_per_epoch, disable=not self._is_rank_zero
            )
            for idx, batch in enumerate(self._dataloader):
                # Start tracking CUDA memory for active steps for just the first epoch
                if (
                    self._is_rank_zero
                    and curr_epoch == 0
                    and self.profiler_profile_memory
                    and idx == self.profiler_wait_steps + self.profiler_warmup_steps
                    and self._device.type == "cuda"
                ):
                    torch.cuda.memory._record_memory_history()

                self._step(batch, idx)

                if (idx + 1) % self._gradient_accumulation_steps == 0:
                    # Get total number of tokens across all ranks to normalize gradients
                    torch.distributed.all_reduce(running_metrics["num_tokens"])

                    # Manually scale the gradients from unnormalized loss by total # of tokens
                    # The inverse operation of the loss normalization done in each batch
                    self.gradient_helper.reattach_grads()

                    self._optimizer.step()
                    self._optimizer.zero_grad(set_to_none=True)
                    # Update the number of steps when the weights are updated
                    self.global_step += 1

                    # Step the learning rate scheduler
                    if self._lr_scheduler is not None:
                        self._lr_scheduler.step()

                    pbar.update(1)
                    pbar.set_description(f"{curr_epoch + 1}|{self.global_step}")

                    # Log per-step metrics
                    if self.global_step % self._log_every_n_steps == 0:
                        self.metrics.log_train_step()


                    # Stop tracking CUDA memory now that active steps are complete
                    if (
                        self._is_rank_zero
                        and curr_epoch == 0
                        and self.profiler_profile_memory
                        and idx
                        == self.profiler_wait_steps
                        + self.profiler_warmup_steps
                        + self.profiler_active_steps
                        and self._device.type == "cuda"
                    ):
                        torch.cuda.memory._record_memory_history(enabled=None)

                    # Step profiler
                    # Note that this is called within gradient accumulation block, hence
                    # will include multiple forward / backward passes if gradient accumulation > 1
                    self._profiler.step()

                    # Run validation after gradient update
                    if (
                        self._run_val_every_n_steps is not None
                        and self.global_step % self._run_val_every_n_steps == 0
                    ):
                        pbar.refresh()
                        self.save_checkpoint(curr_epoch)
                        self.validate()

                if (
                    (idx + 1) // self._gradient_accumulation_steps
                ) == self.max_steps_per_epoch:
                    break

            self.epochs_run += 1
            self.save_checkpoint(curr_epoch)

        self._profiler.stop()

    def cleanup(self) -> None:
        if self._is_rank_zero:
            self._logger.info("Training completed.")
            self._metric_logger.close()
        destroy_process_group()


def get_rank() -> int:
    if not torch.distributed.is_available():
        return 0  # Training on CPU
    if not torch.distributed.is_initialized():
        # LOCAL_RANK from pytorch-lightning
        rank = os.environ.get("LOCAL_RANK") or os.environ.get("RANK")
        if rank is not None:
            return int(rank)
        else:
            return 0
    else:
        return torch.distributed.get_rank()


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    """
    Entry point for the recipe.

    Configurable parameters are read in the following order:
        - Parameters specified in config (see available configs through ``tune ls``)
        - Overwritten by arguments from the command-line
        - Model-specific overrides are applied from models.py based on model_name
    """
    assert cfg.get("model_name") is not None, (
        "model_name must be specified in the config to merge model-specific configurations."
    )
    cfg = merge_model_config(cfg)

    config.log_config(recipe_name="FullFinetuneRecipeDistributed", cfg=cfg)
    recipe = FullFinetuneRecipeDistributed(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
