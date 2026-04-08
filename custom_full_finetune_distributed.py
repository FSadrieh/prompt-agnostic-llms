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
import debugpy

from src.train.metrics import Metrics
from src.data.load_data import get_dataloaders
from src.train.models import merge_model_config
from src.train.gradients import Gradients, FakeGradients


class FullFinetuneRecipeDistributed(FTRecipeInterface):
    """
    Full finetuning recipe for dense transformer-based LLMs such as Llama2. This recipe supports
    distributed training and can be run on a single node (1 to 8 GPUs).

    Features:
        - Activation Checkpointing. This can be controlled using the ``enable_activation_checkpointing``
            flag. Activation checkpointing helps reduce the memory footprint since we no longer keep
            activations in memory and instead recompute them during the backward pass. This is especially
            helpful for larger batch sizes when you're memory constrained. But these savings in memory
            come at the cost of training performance. In most cases training can slow-down quite a bit as
            a result of this activation recomputation.

        - Activation Offloading. This can be controlled using the ``enable_activation_offloading``
            flag. Activation offloading is a technique similar to activations checkpointing that helps
            reduce the memory footprint to prevent OOMs on CUDA and enable bigger batches. Where activations
            checkpointing drops the activation in the forward to recompute it later in the backward,
            activations offloading will drop the activation in the forward to the CPU and bring it
            back during the backward pass. As always, there is a tradeoff--these savings in memory can
            come at the cost of training performance and CPU resources. To recover some runtime cost,
            we've added an option to enable offloading on a different stream to permit overlapping with
            the computation. This option is currently only available on PyTorch 2.5 or later and will
            be enabled by default if an acceptable torch version is found. Activation offloading can be
            used in conjunction with activation checkpointing.

        - Precision. Full fp32 and bf16 training are supported. Precision is controlled using the ``dtype``
            flag. When ``dtype=bf16``, all activations, gradients and optimizer states are in bfloat16. In
            most cases this should halve the memory footprint of full precision (fp32) training, without
            loss in model quality (will depend on the model, training data and other settings). For
            GPUs which do not support bfloat16, we fall back to fp32. Mixed precision training and fp16
            precision are currently not supported.

        - Gradient Accumulation. You can simulate larger batch sizes by accumulating gradients. This is
            controlled using the ``gradient_accumulation_steps`` flag.

                Total Batch Size = batch_size * number of GPUs * gradient accumulation steps.

            For example: with batch_size=1, nproc_per_node=2 and gradient_accumulation_steps=32 we get a
            total batch size of 64.

            Gradient accumulation is especially useful when you are memory constrained. In this case,
            accumulating gradients might give you better training speed than enabling activation
            checkpointing.

        - Checkpointing. Model weights are checkpointed both at the end of each epoch and at the end of
            training. Optimizer state and recipe state (seed, total_epochs, number of epochs run etc) are
            only saved at the end of a given epoch and used in case of resuming training.

            Resuming training is controlled by the ``resume_from_checkpoint`` flag. Mid-epoch checkpointing is
            currently not supported.

            For more details on the checkpointer, please take a look at
            our checkpointer deepdive (https://pytorch.org/torchtune/main/deep_dives/checkpointer.html).

        - Logging. Terminal, Disk, WandB and TensorBoard are all supported.

        - Gradient Clipping. Gradient clipping is supported using the ``clip_grad_norm`` flag. By default,
            ``clip_grad_norm`` is set to ``None``. If you only want to log the grad norm, you can set
            ``clip_grad_norm='inf'``.

    For a full list of example configs for this recipe, run ``tune ls`` on the command line. Each config
    has example commands for how to kick-off training.

    Args:
        cfg (DictConfig): OmegaConf object parsed from yaml file

    Raises:
        ValueError: If ``dtype`` is set to fp16.
        RuntimeError: If ``dtype`` is set to bf16 and the hardware does not support bf16.
        RuntimeError: If ``left_pad_sequence`` is set as the data collator.
        RuntimeError: If ``enable_activation_offloading`` is True and device is not CUDA.
        RuntimeError: If ``enable_activation_offloading`` is True and ``enable_activation_checkpointing`` is False.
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

        # ==================== TRAINING CONFIGURATION ====================
        # Note we have removed optimizer_in_bwd support for this recipe
        self._resume_from_checkpoint = cfg.resume_from_checkpoint
        self._gradient_accumulation_steps = cfg.gradient_accumulation_steps
        self._checkpoint_client = CheckpointClient(cfg)
        self._enable_fp8_training = cfg.get("enable_fp8_training", False)
        self._fp8_recipe_name = cfg.get("fp8_recipe_name", None)

        # ==================== ACTIVATION CHECKPOINTING/OFFLOADING ====================
        self._enable_activation_checkpointing = cfg.get(
            "enable_activation_checkpointing", False
        )
        self._enable_activation_offloading = cfg.get(
            "enable_activation_offloading", False
        )
        self._activation_offloading_use_streams = cfg.get(
            "activation_offloading_use_streams", True
        )
        if self._enable_activation_offloading:
            if device_type != "cuda":
                raise RuntimeError(
                    "enable_activation_offloading should only be True when training on CUDA"
                )
            if not self._enable_activation_checkpointing:
                raise RuntimeError(
                    "enable_activation_offloading should only be True when enable_activation_checkpointing is True"
                )
        elif (
            self._enable_activation_checkpointing
            and cfg.checkpointer.model_type != "LLAMA3_VISION"
        ):
            utils.log_rank_zero(
                self._logger,
                "Hint: enable_activation_checkpointing is True, but enable_activation_offloading isn't. "
                "Enabling activation offloading should reduce memory further.",
            )

        # ==================== TRAINING STATE INITIALIZATION ====================
        # These are public properties which are updated by the checkpoint loader
        # when ``resume_from_checkpoint`` is `True` or validated in tests
        self.seed = training.set_seed(
            seed=cfg.seed, debug_mode=cfg.get("cudnn_deterministic_mode", None)
        )
        self.epochs_run = 0
        self.total_epochs = cfg.epochs
        self.max_steps_per_epoch = cfg.max_steps_per_epoch
        self.global_step = 0

        ### OWN CODE ###
        # ==================== CUSTOM DEBUG & LOGGING INIT ====================

        base_output_dir = os.path.join(cfg.project_dir, "artifacts", cfg.model_name)
        if cfg.offline:
            run_name = "offline"
            self._output_dir = os.path.join(base_output_dir, run_name)
            self._metric_logger = {
                "_component_": "torchtune.training.metric_logging.DiskLogger",
                "log_dir": f"{self._output_dir}/logs",
            }
        else:
            assert cfg.run_name, "You need to provide a run_name when offline is False"
            run_name = cfg.run_name
            # We set for testing the same run name in the config, but of course
            # dont want to overrride the checkpoint so we add _test to the metric logger name
            # and output dir (see below in setup) to not be the same as the checkpoint dir
            cfg.metric_logger.name = f"{run_name}_test" if cfg.run_test else run_name
            self._metric_logger = cfg.metric_logger
            self._output_dir = os.path.join(base_output_dir, run_name)

        # Needed for saving the config
        cfg.output_dir = self._output_dir

        cfg.checkpointer.output_dir = self._output_dir
        cfg.profiler.output_dir = f"{self._output_dir}/profiling_outputs"

        # ==================== METRICS & EVALUATION INIT ====================
        self._run_val_every_n_steps = cfg.get("run_val_every_n_steps", None)
        self._eval_batches = cfg.get("eval_batches", 0)
        self._run_test = cfg.get("run_test", False)
        self.test_on_val_data = cfg.test_on_val_data

        generator_args = {
            "do_sample": cfg.generation.get("do_sample", False),
            "temperature": cfg.generation.get("temperature", 1.0),
            "top_k": cfg.generation.get("top_k", 0),
            "device": self._device,
            "dtype": self._dtype,
            "seed": self.seed,
        }
        self._metrics = Metrics(
            self._device,
            self._dtype,
            self._is_rank_zero,
            self.world_size,
            self._logger,
            self._log_peak_memory_stats,
            generator_args,
        )

        # ==================== Generation INIT ====================
        # The current_checkpoint_dir is used for loading the model in generation.
        # It does not affect where the checkpoints are saved after the setup of
        # self._checkpoint_client (see above)
        self.current_checkpoint_dir = cfg.checkpointer.checkpoint_dir

        # ==================== Gradients ========================
        # To speed up testing we do not look at the gradients for now
        gradient_cls = Gradients if not cfg.run_test else FakeGradients

        self._gradients = gradient_cls(
            self._metrics,
            self.world_size,
            self.rank,
            cfg.get("should_shard_aggregation", False),
            cfg.get("keep_top_k", 0.0),
            cfg.get("use_dare_trim", False),
            cfg.get("gradient_aggregation_type", "mean"),
            cfg.get("shard_size", 1),
            cfg.get("clip_grad_norm", None),
        )

    @property
    def _model_module(self) -> nn.Module:
        """Return the underlying model, regardless of whether DDP wrapping is active."""
        return self._model.module if isinstance(self._model, DDP) else self._model

    def _update_recipe_state(self, ckpt_dict: dict[str, Any]) -> None:
        """
        Updates the recipe state from checkpoint.
        """
        try:
            self.epochs_run = ckpt_dict[training.EPOCHS_KEY]

            # on mismatch, warn the user and prevent the override
            if self.seed != ckpt_dict[training.SEED_KEY]:
                warn(
                    message=(
                        "Config value for seed does not match the checkpoint value, "
                        f"using the checkpoint value: {ckpt_dict[training.SEED_KEY]}"
                    )
                )
                self.seed = ckpt_dict[training.SEED_KEY]
            if self.max_steps_per_epoch != ckpt_dict[training.MAX_STEPS_KEY]:
                warn(
                    message=(
                        "Config value for max_steps_per_epoch does not match the checkpoint value, "
                        f"using the checkpoint value: {ckpt_dict[training.MAX_STEPS_KEY]}"
                    )
                )
                self.max_steps_per_epoch = ckpt_dict[training.MAX_STEPS_KEY]

            # on mismatch, warn the user but allow the override
            if self.total_epochs != ckpt_dict[training.TOTAL_EPOCHS_KEY]:
                warn(
                    message=(
                        "Config value for total_epochs does not match the checkpoint value, "
                        f"using the config value: {self.total_epochs}"
                    )
                )

        except KeyError as e:
            raise KeyError(
                "Checkpoint does not contain the required keys needed for updating recipe state. "
                "Are you sure you passed in the right recipe checkpoint?"
            ) from e

    def setup(self, cfg: DictConfig) -> None:
        """
        Setup the recipe. This includes training state (if resume_from_checkpoint is True),
        model, tokenizer, loss, optimizer, lr scheduler, sampler, and dataloader.
        """
        # ==================== INITIAL SETUP & COMPILATION ====================
        if self._is_rank_zero:
            self._metric_logger = config.instantiate(self._metric_logger)
            # log config with parameter override
            self._metric_logger.log_config(cfg)

        checkpoint_dict = self._load_checkpoint_dict(cfg.run_test, cfg.test_base_model)

        compile = cfg.get("compile")
        compile_bool = bool(compile)
        self._compile_backend = os.environ.get("TORCH_COMPILE_BACKEND", "inductor")

        self._compile_model = compile_bool
        self._compile_loss = compile_bool
        self._compile_optimizer_step = compile_bool
        self._compile_scale_grads = compile_bool
        if isinstance(compile, DictConfig):
            self._compile_model = compile.get("model", True)
            self._compile_loss = compile.get("loss", True)
            self._compile_optimizer_step = compile.get("optimizer_step", False)
            self._compile_scale_grads = compile.get("scale_grads", True)
        if self._compile_model:
            # Capture scalar outputs is required to compile MoE
            torch._dynamo.config.capture_scalar_outputs = True

        # ==================== MODEL & TOKENIZER SETUP ====================
        self._model = self._setup_model(
            cfg_model=cfg.model,
            enable_activation_checkpointing=self._enable_activation_checkpointing,
            enable_activation_offloading=self._enable_activation_offloading,
            activation_offloading_use_streams=self._activation_offloading_use_streams,
            model_state_dict=checkpoint_dict[training.MODEL_KEY],
            ac_mode=cfg.get("ac_mode", None),
            ac_option=cfg.get("ac_option", None),
        )
        tokenizer = config.instantiate(cfg.tokenizer)

        if cfg.get("resize_token_embeddings", False):
            resize_token_embeddings(self._model, tokenizer.vocab_size)

        # ==================== OPTIMIZER & CHECKPOINT RESUMPTION ====================
        self._setup_optimizer(
            cfg_optimizer=cfg.optimizer,
            opt_state_dict=(
                checkpoint_dict[training.OPT_KEY]
                if training.OPT_KEY in checkpoint_dict
                else None
            ),
        )

        if self._resume_from_checkpoint:
            # If async checkpointing is enabled, intermediate checkpoints are saved asynchronously
            # using the DistributedCheckpointer.
            # Therefore the recipe needs to load the distributed checkpoint to restore the training
            # progress.
            if self._enable_async_checkpointing:
                try:
                    checkpoint_dict = (
                        self._checkpoint_client.load_distributed_checkpoint(
                            self._model, self._optimizer
                        )
                    )
                except Exception as e:
                    self._logger.warning(
                        f"Failed to load distributed checkpoint: {e}. Training will start from the base checkpoint."
                    )

            # Update the recipe state from the checkpoint state dict.
            self._update_recipe_state(checkpoint_dict)

        # ==================== LOSS FUNCTION SETUP ====================
        self._loss_fn = config.instantiate(cfg.loss)
        if isinstance(self._loss_fn, SFTLoss):
            self._loss_fn.set_model_output(self._model_module)

        if self._compile_loss:
            training.compile_loss(self._loss_fn, verbose=self._is_rank_zero)

        utils.log_rank_zero(self._logger, "Loss is initialized.")

        # sampler and dataloader depend on the tokenizer and loss_fn and should be
        # setup after both of these are initialized

        ### OWN CODE ####
        # ==================== CUSTOM DATA CONFIGURATION ====================
        tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
        batch_sizes = {
            "train": cfg.batch_size,
            "validation": cfg.get("batch_size_val", cfg.batch_size),
            "test": cfg.get("batch_size_test", cfg.batch_size),
        }

        self._dataloader, self._val_dataloader, self._test_dataloader = get_dataloaders(
            self._data_location,
            self._dataset_name,
            tokenizer_name,
            cfg.run_test,
            batch_sizes,
            self.test_on_val_data,
            self.world_size,
            self.rank,
        ).values()

        # ==================== Setup Helper classes ====================
        tokenizer.pad_id = tokenizer.eos_id
        self._metrics.setup(
            self._model_module.tok_embeddings.weight.shape[0],  # vocab size
            tokenizer,
            self._metric_logger,
        )

        self._gradients.setup(
            self._model_module,
            self._compile_scale_grads,
            self._compile_backend,
        )

        # ==================== TRAINING FINALIZATION ====================
        # Finally update the recipe state which can only be correctly set after all of the
        # other components have been initialized and updated.
        #
        # Number of training steps in each epoch depends on the number of batches produced
        # by the dataloader, the max_steps_per_epoch param set by the user and the
        # gradient_accumulation_steps param. This value is used for logging and tracking
        # training state. The computation should happen after the dataloader has been setup
        self._steps_per_epoch = (
            (len(self._dataloader) // self._gradient_accumulation_steps)
            if self._dataloader is not None
            else 0
        )

        if (
            self.max_steps_per_epoch is not None
            and self.max_steps_per_epoch < self._steps_per_epoch
        ):
            self._steps_per_epoch = self.max_steps_per_epoch
        self.global_step = self.epochs_run * self._steps_per_epoch

        # Setup lr scheduler
        self._lr_scheduler = self._setup_lr_scheduler(
            cfg_lr_scheduler=cfg.get("lr_scheduler", None),
            num_training_steps=self.total_epochs * self._steps_per_epoch,
            last_epoch=self.global_step - 1,
        )

        # Set up profiler, returns DummyProfiler (nullcontext object with no-op `step` method)
        # if cfg is missing profiler key or if `cfg.profiler.enabled = False`
        self._profiler = self._setup_profiler(cfg.get(PROFILER_KEY, None))

    def _load_checkpoint_dict(
        self, run_test: bool, test_base_model: bool
    ) -> dict[str, Any]:
        """
        Loads the checkpoint dict based on the provided configuration.
        If ``run_test`` is False or ``test_base_model`` is True, it loads the base checkpoint.
        Otherwise, it attempts to load the checkpoint from the output directory.
        It checks for the existence of a config.json file in the output directory to determine if
        it should load from there or look for epoch checkpoints. It then updates the checkpoint
        client to point to the correct checkpoint directory for loading the model.
        """
        # Default case we just load the base model
        if not run_test or test_base_model:
            self._logger.info(
                f"Loading base checkpoint. From {self._checkpoint_client._cfg.checkpointer.checkpoint_dir}"
            )
            return self._checkpoint_client.load_base_checkpoint()
        # We want to load a trained model to test therefore we need to load the model from the output path.
        # We load the model attached to the run name. Please give the test run the same run name as training.
        # If there is no config.json in the self._output_dir it means the run failed at some point, so we need to load a validation checkpoint
        if os.path.exists(os.path.join(self._output_dir, "config.json")):
            checkpoint_dir = self._output_dir
        else:
            # We always load the checkpoint with the most global steps
            epoch_dirs = glob(os.path.join(self._output_dir, "step_*"))
            max_steps_checkpoint = max(
                epoch_dirs, key=lambda x: int(x.split("step_")[-1])
            )
            checkpoint_dir = os.path.join(self._output_dir, max_steps_checkpoint)

        # We need to change 3 directories for testing:
        # - self.current_checkpoint_dir: For loading the model in generation
        # - self._checkpoint_client.checkpoint_dir: For loading the model for teacher-forcing validation
        # - self._checkpoint_client.output_dir: To prevent errors where the checkpoint- and output dir are the same in the checkpointer
        self.current_checkpoint_dir = checkpoint_dir
        self._checkpoint_client._cfg.checkpointer.checkpoint_dir = checkpoint_dir
        self._checkpoint_client._cfg.checkpointer.output_dir = (
            self._output_dir + "_test"
        )
        try:
            self._logger.info(
                f"Loading checkpoint from {checkpoint_dir} for testing from {checkpoint_dir}"
            )
            return self._checkpoint_client.load_base_checkpoint()
        except Exception as e:
            raise RuntimeError(
                f"Failed to load checkpoint from {checkpoint_dir}. Make sure the checkpoint directory is correct and contains a valid checkpoint: {e}."
            )

    def _setup_lr_scheduler(
        self,
        cfg_lr_scheduler: Optional[DictConfig],
        num_training_steps: int,
        last_epoch: int,
    ) -> Optional[Optimizer]:
        """
        Set up the learning rate scheduler based on the provided configuration.
        It supports both standard optimization and optimizer-in-backward cases.

        Args:
            cfg_lr_scheduler (Optional[DictConfig]): The learning rate scheduler configuration.
            num_training_steps (int): The total number of training steps.
            last_epoch (int): The index of the last epoch.

        Returns:
            lr_scheduler (Optional[Optimizer]): The learning rate scheduler.
        """
        if cfg_lr_scheduler is None:
            if self._is_rank_zero:
                self._logger.info(
                    "No learning rate scheduler configured. Using constant learning rate."
                )
            return None

        # Instantiate the learning rate scheduler
        lr_scheduler = config.instantiate(
            cfg_lr_scheduler,
            self._optimizer,
            num_training_steps=num_training_steps,
            last_epoch=last_epoch,
        )

        if self._is_rank_zero:
            self._logger.info("Learning rate scheduler is initialized.")

        return lr_scheduler

    def _setup_profiler(
        self, cfg_profiler: Optional[DictConfig] = None
    ) -> Union[torch.profiler.profile, DummyProfiler]:
        """
        Parses the `profiler` section of top-level `cfg` and sets up profiler
        """
        # Missing profiler section in config, assume disabled
        if cfg_profiler is None:
            cfg_profiler = DictConfig({"enabled": False})

        # Check that component is included and set correctly
        if cfg_profiler.get("_component_", None) is None:
            cfg_profiler["_component_"] = "torchtune.training.setup_torch_profiler"
        else:
            assert (
                cfg_profiler.get("_component_")
                == "torchtune.training.setup_torch_profiler"
            ), (
                "Only torch profiler supported currently: component must be `torchtune.training.setup_torch_profiler`"
            )

        profiler, profiler_cfg = config.instantiate(cfg_profiler)

        utils.log_rank_zero(
            self._logger, f" Profiler config after instantiation: {profiler_cfg}"
        )
        if self._is_rank_zero:
            self.profiler_profile_memory = profiler_cfg.get("profile_memory", False)
            if profiler_cfg["enabled"]:
                self.profiler_wait_steps = profiler_cfg["wait_steps"]
                self.profiler_warmup_steps = profiler_cfg["warmup_steps"]
                self.profiler_active_steps = profiler_cfg["active_steps"]

        return profiler

    def _setup_model(
        self,
        cfg_model: DictConfig,
        enable_activation_checkpointing: bool,
        enable_activation_offloading: bool,
        activation_offloading_use_streams: bool,
        model_state_dict: dict[str, Any],
        ac_mode: Optional[str] = None,
        ac_option: Optional[int] = None,
    ) -> nn.Module:
        """
        Model initialization has some important considerations:
              a. Keep setup simple for DDP by instantiating the full model directly on each
                  rank/device.
              b. Every rank loads the full checkpoint so all replicas are identical before DDP
                  verification.
        """

        utils.log_rank_zero(
            self._logger,
            "Distributed training is enabled. Instantiating model and loading checkpoint on all ranks ...",
        )
        init_start = time.perf_counter()

        with training.set_default_dtype(self._dtype), self._device:
            model = config.instantiate(cfg_model)

        if self._compile_model:
            training.compile_model(model, verbose=self._is_rank_zero)

        if self._enable_fp8_training:
            # Requires https://github.com/pytorch/pytorch/pull/148922
            if torch.__version__ < "2.8.0.dev20250318":
                raise RuntimeError(
                    "Float8 fine-tuning requires PyTorch 2.8.0.dev20250318 or later."
                )
            model = convert_to_float8_training(model, self._fp8_recipe_name)

        # We currently have two versions of activation checkpointing in this recipe
        # for testing and BC purposes. ``enable_activation_checkpointing`` controls
        # the older version of AC and this behavior is unchanged
        # ac_mode and ac_option together control selective AC. This is only enabled
        # when these are set AND ``enable_activation_checkpointing`` is set to False
        # We'll clean this up as soon as testing of AC is complete
        if (not enable_activation_checkpointing) and (ac_mode is not None):
            apply_selective_activation_checkpointing(
                model,
                ac_mode,
                ac_option,
            )

        # original activation checkpointing (full) - flip the condition above
        if enable_activation_checkpointing and ac_mode is None:
            training.set_activation_checkpointing(
                model, auto_wrap_policy={modules.TransformerSelfAttentionLayer}
            )

        with training.set_default_dtype(self._dtype), self._device:
            for m in model.modules():
                # RoPE is not covered in state dict
                if hasattr(m, "rope_init"):
                    m.rope_init()

        # Load the full checkpoint directly on every rank for a simple DDP setup.
        model.load_state_dict(model_state_dict, strict=True)

        # activation offloading
        self.activations_handling_ctx = training.get_act_offloading_ctx_manager(
            model, enable_activation_offloading, activation_offloading_use_streams
        )

        # Ensure no params and buffers are on meta device
        training.validate_no_params_on_meta_device(model)

        utils.log_rank_zero(
            self._logger,
            f"Instantiating model and loading checkpoint took {time.perf_counter() - init_start:.2f} secs",
        )

        if self._is_rank_zero and self._device.type != "cpu":
            memory_stats = training.get_memory_stats(device=self._device)
            training.log_memory_stats(memory_stats)

        if self.world_size > 1:
            model = DDP(model, device_ids=[self._device])
            utils.log_rank_zero(self._logger, "Model successfully wrapped with DDP.")

        return model

    def _setup_optimizer(
        self,
        cfg_optimizer: DictConfig,
        opt_state_dict: Optional[dict[str, Any]] = None,
    ):
        optimizer = config.instantiate(cfg_optimizer, self._model.parameters())
        if opt_state_dict:
            training.load_from_full_optimizer_state_dict(
                self._model_module,
                optimizer,
                opt_state_dict,
                self._device,
            )

        utils.log_rank_zero(self._logger, "Optimizer is initialized.")
        self._optimizer = optimizer

        if self._compile_optimizer_step:
            self._optimizer.step = torch.compile(
                self._optimizer.step,
                backend=self._compile_backend,
            )

    def _loss_step(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Make attention mask causal by making it lower triangular.
        attention_mask = batch["attention_mask"]
        seq_len = attention_mask.size(1)
        causal_mask = torch.tril(
            torch.ones((seq_len, seq_len), device=attention_mask.device)
        ).bool()
        attention_mask = attention_mask[:, None, :] & causal_mask

        with self.activations_handling_ctx:
            outputs = self._model(tokens=batch["tokens"], mask=attention_mask)

        # Compute loss
        loss: torch.Tensor = self._loss_fn(outputs, batch["labels"])

        logits: torch.Tensor = self._model_module.output(outputs)

        del outputs
        return loss, logits

    def _step(
        self,
        template_grouped_batches: list[dict[str, torch.Tensor]],
        batch_idx: int,
        is_train: bool = True,
    ) -> None:
        """
        For single template batches we compute gradients and metrics per template,
        by doing the forward and backward pass for each template sequentially.
        This funtion is used in gradient training as well as in validation.

        template_grouped_batches: list[dict[str, torch.Tensor]]: List of batches, each which only one template
        batch_idx: int: Index of the current batch
        """

        for single_template_batch in template_grouped_batches:
            template = single_template_batch.pop("templates", None)[0]
            utils.batch_to_device(single_template_batch, self._device)
            # Calculate the number of unmasked tokens in the current batch
            current_num_tokens = (
                single_template_batch["labels"] != self._loss_fn.ignore_index
            ).sum()
            loss, logits = self._loss_step(single_template_batch)

            # Loss is normalized by default so we multiply by the number of tokens
            # We want to achieve a token weighted mean accross templates and batches
            # We divide later by the total number of tokens
            current_loss = loss * current_num_tokens
            current_loss.backward()

            self._metrics.log_single_batch_metrics(
                self.global_step,
                batch_idx,
                single_template_batch,
                template,
                logits,
                current_loss,
                current_num_tokens,
            )

            self._gradients.get_gradients(self._model_module)
            # We remove the gradients from the model to avoid accumulation across templates
            # We will reapply them later
            self._optimizer.zero_grad(set_to_none=True)

        self._gradients.aggregate_gradients(is_train)
        self._metrics.log_batch_metrics(self.global_step, batch_idx)

    def validate(
        self, is_test: bool = False, test_on_val_data: bool = True
    ) -> dict[str, float]:
        """
        Run validation loop and return average validation loss.

        The validation loop includes teacher forcing loss and gradient computation; and generation.
        """
        self._model.eval()
        self._metrics.setup_validation_metrics(self.current_checkpoint_dir, is_test)

        dataloader = (
            self._test_dataloader
            if is_test and not test_on_val_data
            else self._val_dataloader
        )

        for batch_idx, template_grouped_batches in tqdm(
            enumerate(dataloader),
            disable=not self._is_rank_zero,
            desc="Validating" if not is_test else "Testing",
            total=self._eval_batches if self._eval_batches > 0 else len(dataloader),
        ):
            if batch_idx >= self._eval_batches and self._eval_batches > 0:
                break

            self._step(template_grouped_batches, batch_idx, is_train=False)

        self._model.train()
        return self._metrics.finalize_validation(self.global_step)

    def train(self) -> None:
        """
        The core training loop.
        """
        # clean up before training begins
        training.cleanup_before_training()

        # zero out the gradients before starting training
        self._optimizer.zero_grad()

        self._profiler.start()

        if self._run_test:
            self.validate(is_test=True, test_on_val_data=self.test_on_val_data)
            self._profiler.stop()
            return

        # Validate before training starts
        if self._run_val_every_n_steps is not None:
            self.validate()

        self._metrics.setup_training_metrics()

        # self.epochs_run should be non-zero when we're resuming from a checkpoint
        for curr_epoch in range(self.epochs_run, self.total_epochs):
            pbar = tqdm(total=self._steps_per_epoch, disable=not self._is_rank_zero)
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
                    num_tokens = self._metrics.get_num_tokens()

                    grad_norm = self._gradients.set_gradients(
                        self._model_module, num_tokens
                    )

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
                    self._metrics.log_step_metrics(
                        self.global_step, grad_norm, get_lr(self._optimizer)
                    )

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

    # ==================== HELPERS ====================

    def save_checkpoint(self, epoch: int) -> None:
        """
        Saves the current model and optimizer state to a checkpoint. Saves it based on the global step.
        """
        self._checkpoint_client.save_checkpoint(
            model=self._model_module,
            optimizer=self._optimizer,
            training_progress=TrainingProgress(
                seed=self.seed,
                epochs_run=self.epochs_run,
                total_epochs=self.total_epochs,
                max_steps_per_epoch=self.max_steps_per_epoch,
                dataloader_state_dict=self._dataloader.state_dict(),
                steps_run=self.global_step,
            ),
            epoch=epoch,
            dir_prefix="step",
        )
        # After saving the checkpoint, we can safely update the current checkpoint directory
        self.current_checkpoint_dir = self._output_dir + f"/step_{self.global_step}"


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


def wait_for_debugger(is_rank_zero: bool):
    port = 56789
    if is_rank_zero:
        debugpy.listen(("0.0.0.0", port))
        print(
            f"Waiting for client to attach on port {port}... NOTE: if using docker, you need to forward the port with -p {port}:{port}."
        )
        debugpy.wait_for_client()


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

    config.log_config(recipe_name="GradientBasedFullFinetune", cfg=cfg)
    recipe = FullFinetuneRecipeDistributed(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
