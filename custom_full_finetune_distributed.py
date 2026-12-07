# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Any, Optional, Union

import torch
from omegaconf import DictConfig
from torch import nn
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torchtune import config, modules, training, utils
from torchtune.modules.loss import SFTLoss
from torchtune.modules.peft import (
    AdapterModule,
    get_adapter_params,
    get_lora_module_names,
    set_trainable_params,
    validate_missing_and_unexpected_for_lora,
)
from torchtune.recipe_interfaces import FTRecipeInterface
from torchtune.training import (
    PROFILER_KEY,
    VALID_BACKENDS_FOR_MEMORY_STATS,
    DummyProfiler,
)
from torchtune.training.lr_schedulers import get_lr
from tqdm import tqdm

from src.data.load_data import get_dataloaders
from src.data.tokenizer import BaseTokenizer, get_tokenizer
from src.eval.get_results_for_run import build_results
from src.eval.upload_to_hf import upload_checkpoint_to_hf
from src.train.checkpointer import Checkpointer
from src.train.gradients import Gradients
from src.train.metrics import Metrics
from src.train.models import merge_model_config
from src.train.prob_utils import pool_hidden_states
from src.utils import wait_for_debugger


def _resolve_data_location(project_dir: str, data_dir: Optional[str]) -> str:
    project_root = os.path.abspath(project_dir)
    if data_dir:
        return data_dir if os.path.isabs(data_dir) else os.path.abspath(os.path.join(project_root, data_dir))
    return os.path.join(project_root, "data")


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
            raise ValueError("full fp16 training is not supported with this recipe. Please use bf16 or fp32 instead.")

        # ==================== DISTRIBUTED TRAINING SETUP ====================
        # Set up the backend for distributed training (NCCL, GLOO, etc.)
        self.distributed_backend = "nccl" if device_type == "cuda" else "gloo"
        init_process_group(self.distributed_backend)
        self.world_size, self.rank = utils.get_world_size_and_rank()

        self._is_rank_zero = self.rank == 0
        if cfg.debug:
            wait_for_debugger(self._is_rank_zero)

        # ==================== DATA ARGUMENTS ====================
        self._data_location = _resolve_data_location(cfg.project_dir, cfg.get("data_dir"))
        self._dataset_name = cfg.dataset_name

        # Baselines
        self._batch_mode = cfg.batch_mode

        # ==================== LOGGING CONFIGURATION ====================
        self._log_peak_memory_stats = cfg.get("log_peak_memory_stats", False)
        self._logger = utils.get_logger(cfg.log_level)
        if self._log_peak_memory_stats and self._device.type not in VALID_BACKENDS_FOR_MEMORY_STATS:
            self._logger.info(
                f"log_peak_memory_stats was set to True; however, training device is not in {VALID_BACKENDS_FOR_MEMORY_STATS}."
                "Setting log_peak_memory_stats=False."
            )
            self._log_peak_memory_stats = False

        # ==================== TRAINING CONFIGURATION ====================
        # Note we have removed optimizer_in_bwd support for this recipe
        self._gradient_accumulation_steps = cfg.gradient_accumulation_steps
        self._use_lora = cfg.lora
        self._adapter_config = None

        # ==================== ACTIVATION CHECKPOINTING/OFFLOADING ====================
        self._enable_activation_checkpointing = cfg.get("enable_activation_checkpointing", False)
        self._enable_activation_offloading = cfg.get("enable_activation_offloading", False)
        self._activation_offloading_use_streams = cfg.get("activation_offloading_use_streams", True)
        if self._enable_activation_offloading:
            if device_type != "cuda":
                raise RuntimeError("enable_activation_offloading should only be True when training on CUDA")
            if not self._enable_activation_checkpointing:
                raise RuntimeError(
                    "enable_activation_offloading should only be True when enable_activation_checkpointing is True"
                )
        elif self._enable_activation_checkpointing and cfg.checkpointer.model_type != "LLAMA3_VISION":
            utils.log_rank_zero(
                self._logger,
                "Hint: enable_activation_checkpointing is True, but enable_activation_offloading isn't. "
                "Enabling activation offloading should reduce memory further.",
            )

        # ==================== TRAINING STATE INITIALIZATION ====================
        self.seed = training.set_seed(seed=cfg.seed, debug_mode=cfg.get("cudnn_deterministic_mode", None))
        self.total_epochs = cfg.epochs
        self.max_steps_per_epoch = cfg.max_steps_per_epoch
        self.global_step = 0

        # ==================== CUSTOM DEBUG & LOGGING INIT ====================

        base_output_dir = os.path.join(cfg.project_dir, "artifacts", cfg.model_name)
        self._eval_template_mode = cfg.get("eval_template_mode", "all")
        # Non-default template modes get their own result namespace so e.g. a majority test doesn't overwrite "all" results
        eval_mode_suffix = "" if self._eval_template_mode == "all" else f"_{self._eval_template_mode}"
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
            cfg.metric_logger.name = f"{run_name}_test{eval_mode_suffix}" if cfg.run_test else run_name
            self._metric_logger = cfg.metric_logger
            self._output_dir = os.path.join(base_output_dir, run_name)

        self._run_name = run_name
        self._model_name = cfg.model_name
        self._offline = cfg.offline
        self._test_base_model = cfg.get("test_base_model", False)

        # Needed for saving the config
        cfg.output_dir = self._output_dir

        cfg.checkpointer.output_dir = self._output_dir
        cfg.profiler.output_dir = f"{self._output_dir}/profiling_outputs"

        # ==================== CHECKPOINTER INIT ====================
        self._checkpointer = Checkpointer(cfg, self._logger, self.seed)

        # ==================== METRICS & EVALUATION INIT ====================
        self._run_val_every_n_steps = cfg.get("run_val_every_n_steps", None)
        self._eval_batches = cfg.get("eval_batches", 0)
        self._run_test = cfg.get("run_test", False)
        self._run_test_after_training = cfg.get("run_test_after_training", False)

        generator_args = {
            "do_sample": cfg.generation.get("do_sample", False),
            "temperature": cfg.generation.get("temperature", 1.0),
            "top_k": cfg.generation.get("top_k", 0),
            "device": self._device,
            "dtype": self._dtype,
            "seed": self.seed,
        }
        self._metrics = Metrics(
            device=self._device,
            dtype=self._dtype,
            is_rank_zero=self._is_rank_zero,
            world_size=self.world_size,
            user_logger=self._logger,
            log_peak_memory_stats=self._log_peak_memory_stats,
            generator_args=generator_args,
            checkpointer=self._checkpointer,
            is_single_training=self._batch_mode.startswith("single_"),
            patience=cfg.patience,
            calculate_js_div_and_hidden_sim=cfg.get("calculate_js_div_and_hidden_sim", False),
        )

        # ==================== Gradients ========================
        gradient_cls = Gradients

        self._gradients = gradient_cls(
            self._metrics,
            self.world_size,
            self.rank,
            cfg.get("should_shard_aggregation", False),
            cfg.get("drop_grads_pct", 0.0),
            cfg.get("trim_mode", "random"),
            cfg.get("gradient_aggregation_type", "mean"),
            cfg.get("shard_size", 1),
            cfg.get("clip_grad_norm", None),
        )

        self._do_gradient_manipulation = True

        self._train_step_fn = self._step
        self._val_step_fn = self._step

    @property
    def _model_module(self) -> nn.Module:
        """Return the underlying model, regardless of whether DDP wrapping is active."""
        return self._model.module if isinstance(self._model, DDP) else self._model

    def setup(self, cfg: DictConfig) -> None:
        """
        Setup the recipe. This includes training state (if resume_from_checkpoint is True),
        model, tokenizer, loss, optimizer, lr scheduler, sampler, and dataloader.
        """
        # ==================== INITIAL SETUP & COMPILATION ====================
        if self._is_rank_zero:
            self._metric_logger = config.instantiate(self._metric_logger)
            # log config with parameter override
            cfg.effective_batch_mode = self._batch_mode
            self._metric_logger.log_config(cfg)

        checkpoint_dict = self._checkpointer.load_checkpoint()

        # Restore training progress when resuming from a checkpoint
        self.global_step = checkpoint_dict.pop("global_step", 0)
        if self.global_step > 0:
            utils.log_rank_zero(self._logger, f"Resuming training from global_step={self.global_step}")

        compile = cfg.get("compile")
        compile_bool = bool(compile)
        self._compile_backend = os.environ.get("TORCH_COMPILE_BACKEND", "inductor")

        self._compile_model = compile_bool
        self._compile_loss = compile_bool
        self._compile_optimizer_step = False  # TODO: Currently we do not compile the optimizer as it breaks the scheduler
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
            lora_weights_state_dict=checkpoint_dict.get(training.ADAPTER_KEY),
        )
        tokenizer: BaseTokenizer = get_tokenizer(cfg.tokenizer)

        # ==================== OPTIMIZER SETUP ====================
        self._setup_optimizer(
            cfg_optimizer=cfg.optimizer,
            opt_state_dict=(checkpoint_dict[training.OPT_KEY] if training.OPT_KEY in checkpoint_dict else None),
        )

        # ==================== LOSS FUNCTION SETUP ====================
        self._loss_fn = config.instantiate(cfg.loss)
        if isinstance(self._loss_fn, SFTLoss):
            self._loss_fn.set_model_output(self._model_module)
        self._ignore_index = self._loss_fn.ignore_index

        if self._compile_loss:
            training.compile_loss(self._loss_fn, verbose=self._is_rank_zero)

        utils.log_rank_zero(self._logger, "Loss is initialized.")

        # sampler and dataloader depend on the tokenizer and loss_fn and should be
        # setup after both of these are initialized

        ### OWN CODE ####
        # ==================== CUSTOM DATA CONFIGURATION ====================
        # We ensure that the accumulation and batch sizes stay in sync when updating one of them
        if cfg.train_step_batch_size != cfg.train_micro_batch_size * self.world_size * self._gradient_accumulation_steps:
            raise ValueError(
                f"train_step_batch_size must be equal to train_micro_batch_size*number of GPUs*gradient_accumulation_steps. "
                f"Got train_step_batch_size={cfg.train_step_batch_size}, train_micro_batch_size={cfg.train_micro_batch_size}, "
                f"number of GPUs={self.world_size} and gradient_accumulation_steps={self._gradient_accumulation_steps}."
            )
        # This is the batch size used for the data loader, which is the micro_batch_size accross ranks
        self._train_batch_size = cfg.train_micro_batch_size * self.world_size
        batch_sizes = {
            "train": self._train_batch_size,
            "validation": cfg.val_batch_size,
            "test": cfg.test_batch_size,
        }
        limits = {
            "train": cfg.limit_samples_per_dataset_split[0],
            "validation": cfg.limit_samples_per_dataset_split[1],
            "test": cfg.limit_samples_per_dataset_split[2],
        }
        if cfg.batch_mode in ["coin", "ppcl"] and cfg.train_template_mode != "majority":
            self._logger.warning(
                f"{cfg.batch_mode} must be used with train_template_mode 'majority', but got {cfg.train_template_mode}."
                "Setting train_template_mode to 'majority'."
            )
            cfg.train_template_mode = "majority"

        dataloaders = get_dataloaders(
            data_location=self._data_location,
            dataset_name=self._dataset_name,
            tokenizer_name=tokenizer.name,
            batch_sizes=batch_sizes,
            world_size=self.world_size,
            rank=self.rank,
            train_template_mode=cfg.train_template_mode,
            eval_template_mode=cfg.eval_template_mode,
            batch_mode=cfg.batch_mode,
            limits=limits,
            seed=self.seed,
            single_template_map_path=cfg.get("single_template_map"),
        )
        self._dataloader, self._val_dataloader, self._test_dataloader = (
            dataloaders["train"],
            dataloaders["validation"],
            dataloaders["test"],
        )

        # ==================== Setup Helper classes ====================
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
        # other components have been initialized.
        #
        # Number of training steps in each epoch depends on the number of batches produced
        # by the dataloader, the max_steps_per_epoch param set by the user and the
        # gradient_accumulation_steps param. This value is used for logging and tracking
        # training state. The computation should happen after the dataloader has been setup
        self._steps_per_epoch = (
            (len(self._dataloader) // self._gradient_accumulation_steps) if self._dataloader is not None else 0
        )

        if self.max_steps_per_epoch is not None and self.max_steps_per_epoch < self._steps_per_epoch:
            self._steps_per_epoch = self.max_steps_per_epoch

        # Setup lr scheduler
        self._lr_scheduler = self._setup_lr_scheduler(
            cfg_lr_scheduler=cfg.get("lr_scheduler", None),
            num_training_steps=self.total_epochs * self._steps_per_epoch,
            last_epoch=self.global_step - 1,
        )

        # Set up profiler, returns DummyProfiler (nullcontext object with no-op `step` method)
        # if cfg is missing profiler key or if `cfg.profiler.enabled = False`
        self._profiler = self._setup_profiler(cfg.get(PROFILER_KEY, None))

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
        if cfg_lr_scheduler is None or cfg_lr_scheduler.get("_component_", None) is None:
            if self._is_rank_zero:
                self._logger.info("No learning rate scheduler configured. Using constant learning rate.")
            return None

        # When resuming (last_epoch >= 0), PyTorch requires initial_lr in each param group.
        # torchtune's load_from_full_optimizer_state_dict doesn't restore this key, so we
        # seed it from the base LR captured before the state dict was loaded.
        if last_epoch >= 0:
            for group, base_lr in zip(self._optimizer.param_groups, self._optimizer_base_lrs):
                group["initial_lr"] = base_lr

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

    def _setup_profiler(self, cfg_profiler: Optional[DictConfig] = None) -> Union[torch.profiler.profile, DummyProfiler]:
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
                cfg_profiler.get("_component_") == "torchtune.training.setup_torch_profiler"
            ), "Only torch profiler supported currently: component must be `torchtune.training.setup_torch_profiler`"

        profiler, profiler_cfg = config.instantiate(cfg_profiler)

        utils.log_rank_zero(self._logger, f" Profiler config after instantiation: {profiler_cfg}")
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
        lora_weights_state_dict: Optional[dict[str, Any]] = None,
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

        if self._use_lora:
            self._adapter_config = {
                "r": cfg_model.lora_rank,
                "lora_alpha": cfg_model.lora_alpha,
                "target_modules": get_lora_module_names(
                    list(cfg_model.lora_attn_modules),
                    cfg_model.apply_lora_to_mlp,
                    getattr(cfg_model, "apply_lora_to_output", False),
                ),
                "peft_type": "LORA",
            }
            set_trainable_params(model, get_adapter_params(model))

        if self._compile_model:
            training.compile_model(model, verbose=self._is_rank_zero)

        if enable_activation_checkpointing:
            training.set_activation_checkpointing(model, auto_wrap_policy={modules.TransformerSelfAttentionLayer})

        if self._use_lora:
            if lora_weights_state_dict is not None:
                lora_missing, lora_unexpected = training.load_from_full_model_state_dict(
                    model,
                    lora_weights_state_dict,
                    self._device,
                    cpu_offload=False,
                )
            else:
                lora_missing, lora_unexpected = None, None

            with training.set_default_dtype(self._dtype), self._device:
                for m in model.modules():
                    if (isinstance(m, AdapterModule)) and lora_weights_state_dict is None:
                        # lora may not be covered in state dict
                        # if finetune for the 1st time
                        m.to_empty(device=self._device)
                        m.initialize_parameters()

                    if hasattr(m, "rope_init"):
                        m.rope_init()

            base_missing, base_unexpected = training.load_from_full_model_state_dict(
                model,
                model_state_dict,
                self._device,
                cpu_offload=False,
            )
            for m in model.modules():
                if hasattr(m, "initialize_dora_magnitude"):
                    m.initialize_dora_magnitude()

            validate_missing_and_unexpected_for_lora(
                lora_attn_modules=list(cfg_model.lora_attn_modules),
                apply_lora_to_mlp=cfg_model.apply_lora_to_mlp,
                apply_lora_to_output=getattr(cfg_model, "apply_lora_to_output", False),
                state_dict_keys=model.state_dict().keys(),
                base_missing=base_missing,
                base_unexpected=base_unexpected,
                lora_missing=lora_missing,
                lora_unexpected=lora_unexpected,
            )
        else:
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
        optimizer = config.instantiate(cfg_optimizer, [p for p in self._model.parameters() if p.requires_grad])
        # Capture base LRs before state dict loading overwrites them with the scheduled (post-warmup) LR.
        # Used later by _setup_lr_scheduler to correctly seed initial_lr when resuming.
        self._optimizer_base_lrs = [group["lr"] for group in optimizer.param_groups]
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

    def _loss_step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Make attention mask causal by making it lower triangular.
        attention_mask = batch["attention_mask"]
        seq_len = attention_mask.size(1)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=attention_mask.device)).bool()
        causal_attention_mask = attention_mask[:, None, :] & causal_mask

        with self.activations_handling_ctx:
            outputs = self._model(tokens=batch["tokens"], mask=causal_attention_mask)

        # Compute loss
        loss: torch.Tensor = self._loss_fn(outputs, batch["labels"])

        logits: torch.Tensor = self._model_module.output(outputs)

        pooled_hidden_lm, pooled_hidden_gen = pool_hidden_states(outputs, attention_mask, batch["labels"], self._ignore_index)

        del outputs
        return loss, logits, pooled_hidden_lm, pooled_hidden_gen

    def _step(
        self,
        template_grouped_batches: list[dict[str, torch.Tensor]],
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
            templates = single_template_batch.pop("templates", None)
            utils.batch_to_device(single_template_batch, self._device)
            # Calculate the number of unmasked tokens in the current batch
            current_num_tokens = (single_template_batch["labels"] != self._ignore_index).sum()
            loss, logits, pooled_hidden_lm, pooled_hidden_gen = self._loss_step(single_template_batch)

            # Loss is normalized by default so we multiply by the number of tokens
            # We want to achieve a token weighted mean accross templates and batches
            # We divide later by the total number of tokens
            current_loss = loss * current_num_tokens

            self._metrics.log_single_batch_metrics(
                single_template_batch,
                templates,
                logits,
                current_loss,
                current_num_tokens,
                pooled_hidden_lm,
                pooled_hidden_gen,
            )
            if self._do_gradient_manipulation:
                current_loss.backward()
                self._gradients.get_gradients(self._model_module)
                # We remove the gradients from the model to avoid accumulation across templates
                # We will reapply them later
                self._optimizer.zero_grad(set_to_none=True)

        if self._do_gradient_manipulation:
            self._gradients.aggregate_gradients(is_train)
        self._metrics.log_batch_metrics()

    def validate(self, val_mode: str, test_on_val_data: bool = True, full_dataset: bool = False) -> bool:
        """
        Run validation loop and return average validation loss.

        The validation loop includes teacher forcing loss and gradient computation; and generation.
        """
        self._model.eval()
        self._metrics.setup_validation_metrics(val_mode, test_on_val_data)

        if val_mode == "test" and not test_on_val_data:
            dataloader = self._test_dataloader
        else:
            dataloader = self._val_dataloader

        eval_batches = self._eval_batches if self._eval_batches > 0 and not full_dataset else len(dataloader)

        for batch_idx, template_grouped_batches in tqdm(
            enumerate(dataloader),
            disable=not self._is_rank_zero,
            desc=f"Running validation with {val_mode}",
            total=eval_batches,
        ):
            if batch_idx >= eval_batches:
                break
            context = torch.enable_grad() if self._do_gradient_manipulation else torch.no_grad()
            with context:
                self._val_step_fn(template_grouped_batches, is_train=False)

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
        should_early_stop = False

        self._profiler.start()

        if self._run_test:
            self.validate("test", test_on_val_data=False, full_dataset=True)
            self.validate("test", test_on_val_data=True, full_dataset=True)
            self._post_test_hub_upload()
            self._profiler.stop()
            return

        # Validate before training starts
        if self._run_val_every_n_steps is not None:
            self.validate("val")

        self._metrics.setup_training_metrics()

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
            if should_early_stop:
                break

            for idx, batch in enumerate(islice(self._dataloader, batches_to_skip, None)):
                # actual_idx is the position within the epoch (needed for logging and max_steps check)
                actual_idx = idx + batches_to_skip
                self._train_step_fn(batch)

                if (idx + 1) % self._gradient_accumulation_steps == 0:
                    # Get total number of tokens across all ranks to normalize gradients
                    num_tokens = self._metrics.get_num_tokens()

                    if self._do_gradient_manipulation:
                        grad_norm = self._gradients.set_gradients(self._model_module, num_tokens)
                    else:
                        grad_norm = self._gradients.scale_and_clip_grads(self._model_module, num_tokens)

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
                    self._metrics.log_step_metrics(self.global_step, grad_norm, get_lr(self._optimizer))

                    # Step profiler
                    # Note that this is called within gradient accumulation block, hence
                    # will include multiple forward / backward passes if gradient accumulation > 1
                    self._profiler.step()

                    # Run validation after n steps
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
                        should_early_stop = self.validate("val")

                if ((actual_idx + 1) // self._gradient_accumulation_steps) == self.max_steps_per_epoch or should_early_stop:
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

        self._profiler.stop()

        if should_early_stop:
            utils.log_rank_zero(self._logger, f"Early stopping at epoch {curr_epoch+1} and global_step {self.global_step}.")

        if self._run_test_after_training:
            checkpoint_dict = self._checkpointer.prepare_for_post_training_test()
            if self._use_lora:
                training.load_from_full_model_state_dict(
                    self._model_module,
                    checkpoint_dict[training.MODEL_KEY],
                    self._device,
                    cpu_offload=False,
                )
                # The saved checkpoint has LoRA merged into the base weights. Zero out the
                # in-memory adapter parameters so the merged weight is not applied twice.
                for p in get_adapter_params(self._model_module).values():
                    p.data.zero_()
            else:
                self._model_module.load_state_dict(checkpoint_dict[training.MODEL_KEY])
            self.validate("test", test_on_val_data=False, full_dataset=True)
            self.validate("test", test_on_val_data=True, full_dataset=True)
            self._post_test_hub_upload()

    def _post_test_hub_upload(self) -> None:
        """Upload test results and the model checkpoint to HF Hub."""
        if not self._is_rank_zero or self._offline:
            return

        try:
            for split in ("test", "val"):
                try:
                    build_results(
                        run_name=self._run_name,
                        model_name=self._model_name,
                        split=split,
                        overwrite=True,
                        artifact_path=Path(self._output_dir),
                        template_mode=self._eval_template_mode,
                    )
                    utils.log_rank_zero(self._logger, f"Uploaded {split} results to HF Hub.")
                except FileNotFoundError:
                    pass  # this split was not evaluated in this run
        except Exception as e:
            utils.log_rank_zero(self._logger, f"Result upload failed (non-fatal): {e}")

        if self._test_base_model:
            utils.log_rank_zero(self._logger, "Tested base model; skipping checkpoint upload to HF Hub.")
            return
        try:
            upload_checkpoint_to_hf(self._checkpointer.current_checkpoint_dir, self._run_name)
            utils.log_rank_zero(self._logger, f"Uploaded model checkpoint to HF Hub: {self._run_name}")
        except Exception as e:
            utils.log_rank_zero(self._logger, f"Checkpoint upload failed (non-fatal): {e}")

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
    assert (
        cfg.get("model_name") is not None
    ), "model_name must be specified in the config to merge model-specific configurations."
    cfg = merge_model_config(cfg)

    config.log_config(recipe_name="GradientBasedFullFinetune", cfg=cfg)
    recipe = FullFinetuneRecipeDistributed(cfg=cfg)
    recipe.setup(cfg=cfg)
    recipe.train()
    recipe.cleanup()


if __name__ == "__main__":
    sys.exit(recipe_main())
