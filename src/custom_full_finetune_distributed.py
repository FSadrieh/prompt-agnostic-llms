# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import time
from functools import partial
from typing import Any, Optional, Union
from warnings import warn

import torch
from omegaconf import DictConfig
from torch import nn
from torch.distributed import destroy_process_group, init_process_group
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import parallelize_module
from torch.optim import Optimizer
from torchao.float8 import precompute_float8_dynamic_scale_for_fsdp
from torchmetrics.text import BLEUScore, Perplexity, ROUGEScore, SQuAD
from torchtune import config, modules, training, utils
from torchtune.modules.embedding_utils import resize_token_embeddings
from torchtune.modules.loss import SFTLoss
from torchtune.modules.moe import utils as moe_utils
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
from torchtune.training.quantization import (
    convert_to_float8_training,
    is_fp8_tensorwise_scaling,
)
from tqdm import tqdm
from glob import glob

import wandb
from src.data.load_data import get_dataloaders
from src.generation.generate import InferenceRecipe
from src.generation.utils import (
    decode_with_truncation,
    make_sanity_check,
    populate_sample_table,
)
from src.train.utils import (
    calculate_single_template_batches_losses,
    calculate_total_metrics,
    wait_for_debugger,
    normalize_per_template_metrics,
    initialize_acc,
)


class FullFinetuneRecipeDistributed(FTRecipeInterface):
    """
    Full finetuning recipe for dense transformer-based LLMs such as Llama2. This recipe supports
    distributed training and can be run on a single node (1 to 8 GPUs).

    Features:
        - FSDP. Supported using PyTorch's FSDP APIs. CPU offload of parameters, gradients, and optimizer states
            is supported via ``fsdp_cpu_offload``. Resharding of parameters after the forward pass is
            done by default (corresponding to FULL_SHARD sharding strategy), but can be disabled by setting the config
            ``fsdp_reshard_after_forward`` to False (this corresponds to SHARD_GRAD_OP sharding strategy).
            DDP is currently not supported. Training on CPU is not supported.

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
        self._enable_async_checkpointing = cfg.get("enable_async_checkpointing", False)
        self.fsdp_cpu_offload = cfg.get("fsdp_cpu_offload", False)
        self.distributed_backend = training.get_distributed_backend(
            device_type,
            offload_ops_to_cpu=self.fsdp_cpu_offload
            or self._enable_async_checkpointing,
        )
        init_process_group(self.distributed_backend)
        self.world_size, self.rank = utils.get_world_size_and_rank()
        self._is_rank_zero = self.rank == 0
        if cfg.debug:
            wait_for_debugger(self._is_rank_zero)

        # Initialize distributed variables
        self.tp_plan = cfg.get("tensor_parallel_plan", None)
        self.tp_degree = cfg.get("tensor_parallel_dim", 1)
        if self.tp_degree > 1 and self.tp_plan is None:
            raise ValueError(
                "Tensor Parallel plan needs to be provided when tensor parallel is enabled."
            )
        if self.tp_degree > 1:
            # DTensor does not support grouped_mm yet
            moe_utils.use_grouped_mm = False
        self.cp_degree = cfg.get("context_parallel_dim", 1)
        data_shard = cfg.get("data_parallel_shard_dim", -1)  # -1 means to infer
        data_replicate = cfg.get("data_parallel_replicate_dim", 1)

        # Set up n-d device mesh
        self.parallel_dims = training.ParallelDims(
            dp_replicate=data_replicate,
            dp_shard=data_shard,
            tp=self.tp_degree,
            cp=self.cp_degree,
            world_size=self.world_size,
        )
        self.world_mesh = self.parallel_dims.build_mesh(device_type=device_type)
        if self.parallel_dims.dp_enabled:
            dp_mesh = self.world_mesh["dp"]
            self.dp_degree, self.dp_rank = (
                dp_mesh.size(),
                dp_mesh.get_local_rank(),
            )
        else:
            self.dp_degree, self.dp_rank = 1, 0

        # ==================== DATA ARGUMENTS ====================
        self._data_location = os.path.join(cfg.project_dir, "data")
        self._dataset_name = cfg.dataset.name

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

        # ==================== TRAINING CONFIGURATION ====================
        # Note we have removed optimizer_in_bwd support for this recipe
        self._resume_from_checkpoint = cfg.resume_from_checkpoint
        self._gradient_accumulation_steps = cfg.gradient_accumulation_steps
        self._clip_grad_norm = cfg.get("clip_grad_norm", None)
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
        if (
            self._enable_activation_offloading
            and self._activation_offloading_use_streams
            and self.parallel_dims.tp_enabled
        ):
            warn(
                message=(
                    "Using activation offloading with streams is not advised in tensor parallel, and may "
                    "cause unstable training. It is advised to set activation_offloading_use_streams: False"
                )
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

        if cfg.offline:
            self._metric_logger = {
                "_component_": "torchtune.training.metric_logging.DiskLogger",
                "log_dir": f"{self._output_dir}/logs",
            }
            run_name = "offline"
        else:
            assert cfg.run_name, "You need to provide a run_name when offline is False"
            run_name = cfg.run_name
            # We set for testing the same run name in the config, but of course
            # dont want to overrride the checkpoint so we add _test to the metric logger name
            # and output dir (see below in setup) to not be the same as the checkpoint dir
            cfg.metric_logger.name = f"{run_name}_test" if cfg.run_test else run_name
            self._metric_logger = cfg.metric_logger

        self._output_dir = os.path.join(
            cfg.project_dir, "artifacts", cfg.model_name, run_name
        )
        # Needed for saving the config
        cfg.output_dir = self._output_dir

        cfg.checkpointer.output_dir = self._output_dir
        cfg.profiler.output_dir = f"{self._output_dir}/profiling_outputs"

        # ==================== METRICS & EVALUATION INIT ====================
        self._run_val_every_n_steps = cfg.get("run_val_every_n_steps", None)
        self._eval_batches = cfg.get("eval_batches", 0)
        self._run_test = cfg.get("run_test", False)
        self.acc = None
        self.acc_per_template = {}
        self.squad = SQuAD(
            dist_sync_on_step=True,
        ).to(self._device)
        self.rouge = ROUGEScore(
            dist_sync_on_step=True,
        ).to(self._device)
        self.bleu = BLEUScore(
            dist_sync_on_step=True,
        ).to(self._device)
        self.ppl = Perplexity(
            ignore_index=-100, dist_sync_on_step=False, sync_on_compute=False
        ).to(self._device)

        # ==================== Generation INIT ====================
        self.generator = InferenceRecipe(
            cfg=cfg,
            device=self._device,
            dtype=self._dtype,
            seed=self.seed,
        )
        # The current_checkpoint_dir is used for loading the model in generation.
        # It does not affect where the checkpoints are saved after the setup of
        # self._checkpoint_client (see above)
        self.current_checkpoint_dir = cfg.checkpointer.checkpoint_dir

        self.sanity_check_generation = cfg.sanity_check_generation

        # ==================== Miscellaneous ====================
        self.inner_train = self._get_inner_training_loop()

        self.sample_table = wandb.Table(
            columns=[
                "timestep",
                "template",
                "prompt",
                "pred",
                "pred_with_st",
                "label",
            ],
            log_mode="INCREMENTAL",
        )
        self.sample_table_data = {}
        self.samples_in_sample_table = 2

        self._evaluate_gradients_in_val = cfg.get("evaluate_gradients_in_val", False)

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
        if self.fsdp_cpu_offload:
            # Utilize all available CPU cores for intra-op parallelism. This provides ~2x
            # speed up when benchmarking fused AdamW on CPU
            training.set_torch_num_threads()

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

        # This indirection is needed to apply torch.compile to scale_grads step.
        self._grad_scaler = training.scale_grads_
        if self._compile_scale_grads:
            self._grad_scaler = torch.compile(
                self._grad_scaler, backend=self._compile_backend
            )

        # ==================== MODEL & TOKENIZER SETUP ====================
        self._model = self._setup_model(
            cfg_model=cfg.model,
            enable_activation_checkpointing=self._enable_activation_checkpointing,
            enable_activation_offloading=self._enable_activation_offloading,
            activation_offloading_use_streams=self._activation_offloading_use_streams,
            custom_sharded_layers=cfg.get("custom_sharded_layers", None),
            fsdp_cpu_offload=self.fsdp_cpu_offload,
            reshard_after_forward=cfg.get("fsdp_reshard_after_forward", True),
            model_state_dict=checkpoint_dict[training.MODEL_KEY],
            ac_mode=cfg.get("ac_mode", None),
            ac_option=cfg.get("ac_option", None),
        )
        self._tokenizer = config.instantiate(cfg.tokenizer)

        if cfg.get("resize_token_embeddings", False):
            resize_token_embeddings(self._model, self._tokenizer.vocab_size)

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
            self._loss_fn.set_model_output(self._model)

        if self._compile_loss:
            training.compile_loss(self._loss_fn, verbose=self._is_rank_zero)

        utils.log_rank_zero(self._logger, "Loss is initialized.")

        # sampler and dataloader depend on the tokenizer and loss_fn and should be
        # setup after both of these are initialized

        ### OWN CODE ####
        # ==================== CUSTOM DATA CONFIGURATION ====================
        self._tokenizer.pad_id = self._tokenizer.eos_id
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
            cfg.dataset.get("firstn_datasets", None),
            cfg.run_test,
            self.train_data_mode,
            batch_sizes,
            cfg.get("sanity_check_dataloading", False),
        )

        if cfg.dataset.get("only_tokenize_data", False):
            self._logger.info(
                "only_tokenize_data is set to True. Exiting after data tokenization."
            )
            sys.exit(0)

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

        ### OWN CODE ###
        self.acc = initialize_acc(
            self._model.tok_embeddings.weight.shape[0],
            self._device,
        )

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
        # If there is no config.json in the self._output_dir it means the run failed at some point, so we need to load a epoch checkpoint
        if os.path.exists(os.path.join(self._output_dir, "config.json")):
            checkpoint_dir = self._output_dir
        else:
            # We save the real epoch checkpoints in epoch_{epoch} directories, but for validation in the middle
            # of the training also one in epoch_{max_epochs + 100}. We check the two highest epoch checkpoints to
            # find the latest checkpoint. the biggest real checkpoint and the epoch_{max_epochs + 100}. For the
            # epoch_{max_epochs + 100} checkpoint we need to check the checkpoint_info.txt file to find the real epoch
            epoch_dirs = glob(os.path.join(self._output_dir, "epoch_*"))
            epochs = [
                int(epoch_dir.split("epoch_")[-1])
                for epoch_dir in epoch_dirs
                if os.path.isdir(epoch_dir)
            ]
            valdidation_checkpoint = f"epoch_{max(epochs)}"
            validation_real_epoch = int(
                open(
                    os.path.join(
                        self._output_dir, valdidation_checkpoint, "checkpoint_info.txt"
                    ),
                    "r",
                ).read()
            )
            epochs.pop(epochs.index(max(epochs)))
            if not epochs or validation_real_epoch >= max(epochs):
                checkpoint_dir = os.path.join(self._output_dir, valdidation_checkpoint)
            else:
                checkpoint_dir = os.path.join(self._output_dir, f"epoch_{max(epochs)}")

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
        fsdp_cpu_offload: bool,
        reshard_after_forward: bool,
        model_state_dict: dict[str, Any],
        custom_sharded_layers: Optional[list[str]] = None,
        ac_mode: Optional[str] = None,
        ac_option: Optional[int] = None,
    ) -> nn.Module:
        """
        Model initialization has some important considerations:
           a. To minimize GPU peak memory, we initialize the model on meta device with
              the right dtype
           b. All ranks calls ``load_state_dict`` without peaking CPU RAMs since
              full state dicts are loaded with ``torch.load(mmap=True)``
        """

        utils.log_rank_zero(
            self._logger,
            "Distributed training is enabled. Instantiating model and loading checkpoint on Rank 0 ...",
        )
        init_start = time.perf_counter()

        with training.set_default_dtype(self._dtype), torch.device("meta"):
            model = config.instantiate(cfg_model)

        if self._compile_model:
            training.compile_model(model, verbose=self._is_rank_zero)

        if self._enable_fp8_training:
            # Requires https://github.com/pytorch/pytorch/pull/148922
            if torch.__version__ < "2.8.0.dev20250318":
                raise RuntimeError(
                    "Float8 fine-tuning requires PyTorch 2.8.0.dev20250318 or later."
                )
            if self.tp_plan is not None:
                raise ValueError(
                    "FP8 training does not support tensor parallelism yet. "
                    "This will be enabled in the near future."
                )
            if self.cp_degree > 1:
                raise ValueError(
                    "Context Parallel for fp8 training is not currently supported"
                )
            model = convert_to_float8_training(model, self._fp8_recipe_name)

        # Apply tensor parallelism to the model
        if self.parallel_dims.tp_enabled:
            if not self.parallel_dims.dp_enabled and self.fsdp_cpu_offload:
                raise ValueError(
                    "Tensor parallelism is not supported with FSDP CPU offloading when data parallelism is disabled."
                )
            # Use the local number (num_heads, num_kv_heads, embed_dim) to account for tensor parallel
            model = training.prepare_mha_for_tp(model, self.world_mesh["tp"])
            if self.tp_plan is not None:
                self.tp_plan = config.instantiate(
                    self.tp_plan,
                    model=model,
                )
            parallelize_module(
                model,
                self.world_mesh["tp"],
                parallelize_plan=self.tp_plan,
            )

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

        # Apply Fully Sharded Data Parallelism to the model
        if self.parallel_dims.dp_shard_enabled:
            fsdp_shard_conditions = [
                partial(
                    training.get_shard_conditions,
                    names_to_match=custom_sharded_layers,
                )
            ]

            if self.parallel_dims.dp_replicate_enabled:
                dp_mesh_dim_names = ("dp_replicate", "dp_shard")
            else:
                dp_mesh_dim_names = ("dp_shard",)

            training.shard_model(
                model=model,
                shard_conditions=fsdp_shard_conditions,
                cpu_offload=fsdp_cpu_offload,
                reshard_after_forward=reshard_after_forward,
                dp_mesh=self.world_mesh[dp_mesh_dim_names],
            )

        # Define context manager for context parallelism
        self.context_parallel_manager = training.get_context_parallel_manager(
            enabled=self.cp_degree > 1,
            world_mesh=self.world_mesh,
            model=model,
        )

        with training.set_default_dtype(self._dtype), self._device:
            for m in model.modules():
                # RoPE is not covered in state dict
                if hasattr(m, "rope_init"):
                    m.rope_init()

        # This method will convert the full model state dict into a sharded state
        # dict and load into the model
        training.load_from_full_model_state_dict(
            model,
            model_state_dict,
            self._device,
            strict=True,
            cpu_offload=fsdp_cpu_offload,
        )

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

        # synchronize before training begins
        if self._device.type != "cpu":
            torch.distributed.barrier(device_ids=[self._device.index])

        return model

    def _setup_optimizer(
        self,
        cfg_optimizer: DictConfig,
        opt_state_dict: Optional[dict[str, Any]] = None,
    ):
        optimizer = config.instantiate(cfg_optimizer, self._model.parameters())
        if opt_state_dict:
            training.load_from_full_optimizer_state_dict(
                self._model,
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
        # Shape [b, s], needed for the loss not the model
        labels = batch["labels"]

        with self.activations_handling_ctx:
            outputs = self._model(tokens=batch["tokens"])

        # post process for third party loss functions
        if not isinstance(self._loss_fn, modules.loss.SFTLoss):
            labels = labels.reshape(-1)
            outputs = outputs.reshape(-1, outputs.size(-1))
            if isinstance(outputs, DTensor):
                outputs = outputs.full_tensor()

        # Compute loss
        loss: torch.Tensor = self._loss_fn(outputs, labels)

        logits: torch.Tensor = self._model.output(outputs)

        del outputs
        return loss, logits

    def validate(self, is_test: bool = False) -> dict[str, float]:
        """
        Run validation loop and return average validation loss.

        The validation loop includes teacher forcing loss and gradient computation; and generation.
        """
        running_metrics, running_metrics_per_template = self._setup_validation()

        dataloader = self._test_dataloader if is_test else self._val_dataloader

        for batch_idx, template_grouped_batches in tqdm(
            enumerate(dataloader),
            disable=not self._is_rank_zero,
            desc="Validating" if not is_test else "Testing",
            total=self._eval_batches if self._eval_batches > 0 else len(dataloader),
        ):
            if batch_idx >= self._eval_batches and self._eval_batches > 0:
                break

            running_metrics, metrics_per_template = (
                self._get_gradients_and_metrics_per_template(
                    template_grouped_batches,
                    running_metrics,
                    batch_idx,
                    should_calculate_val_metrics=True,
                    should_evaluate_gradients=self._evaluate_gradients_in_val,
                )
            )

            running_metrics, running_metrics_per_template = self._validation_log_batch(
                batch_idx,
                running_metrics,
                running_metrics_per_template,
                metrics_per_template,
            )

        return self._finalize_validation(
            running_metrics, running_metrics_per_template, is_test
        )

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
        running_metrics = {}

        # Initialize grads storage
        self.grads: torch.Tensor = torch.tensor([])

        self._profiler.start()

        if self._run_test:
            self.validate(is_test=True)
            self._profiler.stop()
            return

        # Validate before training starts
        if self._run_val_every_n_steps is not None:
            self.validate()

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

                running_metrics = self.inner_train(idx, batch, running_metrics)

                if (idx + 1) % self._gradient_accumulation_steps == 0:
                    # Get total number of tokens across all ranks to normalize gradients
                    torch.distributed.all_reduce(running_metrics["num_tokens"])

                    # Manually scale the gradients from unnormalized loss by total # of tokens
                    # The inverse operation of the loss normalization done in each batch
                    self._grad_scaler(
                        list(self._model.parameters()),
                        self.world_size / running_metrics["num_tokens"],
                        False if self.parallel_dims.tp_enabled else None,
                    )

                    if self._clip_grad_norm is not None:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self._model.parameters(),
                            max_norm=float(self._clip_grad_norm),
                        )
                        # If sharded, collect the DTensor here
                        if isinstance(grad_norm, DTensor):
                            grad_norm = grad_norm.full_tensor()
                    self._optimizer.step()
                    self._optimizer.zero_grad(set_to_none=True)
                    # Update the number of steps when the weights are updated
                    self.global_step += 1

                    # Step the learning rate scheduler
                    if self._lr_scheduler is not None:
                        self._lr_scheduler.step()

                    # If float8 training is enabled, perform a single all-reduce to compute the
                    # scale for all float8 parameters efficiently instead of doing many small
                    # all-reduces for each parameter
                    if (
                        self._enable_fp8_training
                        and is_fp8_tensorwise_scaling(self._fp8_recipe_name)
                        and self.dp_degree > 1
                    ):
                        precompute_float8_dynamic_scale_for_fsdp(self._model)

                    pbar.update(1)
                    pbar.set_description(f"{curr_epoch + 1}|{self.global_step}")

                    # Log per-step metrics
                    if self.global_step % self._log_every_n_steps == 0:
                        # We collect the metrics to rank 0 and log from there
                        total_metrics = calculate_total_metrics(running_metrics)

                        if self._is_rank_zero:
                            time_per_step = time.perf_counter() - t0
                            log_dict = {
                                "train/loss": total_metrics["loss"],
                                "lr": get_lr(self._optimizer),
                                "tokens_per_second_per_gpu": (
                                    total_metrics["num_tokens"]
                                    / self.parallel_dims.non_data_parallel_size
                                )
                                / (time_per_step * self.world_size),
                            }
                            for key, value in total_metrics.items():
                                if key not in ["num_tokens", "loss"]:
                                    log_dict[f"train/{key}"] = value
                            if self._log_peak_memory_stats:
                                log_dict.update(
                                    training.get_memory_stats(device=self._device)
                                )
                            if self._clip_grad_norm is not None:
                                log_dict.update({"grad_norm": grad_norm})
                            self._metric_logger.log_dict(
                                log_dict,
                                step=self.global_step,
                            )

                    # Reset running stats for the next step
                    running_metrics = {}
                    t0 = time.perf_counter()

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
                        self.save_checkpoint(curr_epoch, real_ckpt=False)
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

    def generate(
        self, batch: dict[str, torch.Tensor], batch_idx: int, template_name: str
    ) -> float:
        """
        Generate while training to log EM and F1 scores. Returns the exact match for the batch.
        """
        prompts = batch["prompt"]
        labels = batch["generation_label"]
        attention_mask = prompts.ne(self._tokenizer.pad_id).long()

        predictions = self.generator.generate(
            prompts=prompts,
            attention_mask=attention_mask,
            max_new_tokens=labels.shape[1],
        )

        # Decode labels and predictions
        pred_text = [
            decode_with_truncation(self._tokenizer, p) for p in predictions.tolist()
        ]
        label_text = [
            decode_with_truncation(self._tokenizer, label) for label in labels.tolist()
        ]

        # Get it into the squad format
        squad_label = [
            {"id": str(i), "answers": {"text": [text], "answer_start": [0]}}
            for i, text in enumerate(label_text)
        ]
        squad_pred = [
            {"id": str(i), "prediction_text": text} for i, text in enumerate(pred_text)
        ]

        self.squad.update(preds=squad_pred, target=squad_label)
        for i, pred in enumerate(pred_text):
            self.bleu.update(preds=[pred], target=[[label_text[i]]])
        self.rouge.update(preds=pred_text, target=label_text)

        if batch_idx == 0:
            # Takes some time so should be used sparingly
            if self.sanity_check_generation:
                make_sanity_check(
                    prompts,
                    attention_mask,
                    labels,
                    predictions,
                    self.generator,
                    self._tokenizer,
                )

            if self._is_rank_zero:
                self.sample_table_data[template_name] = populate_sample_table(
                    self._tokenizer,
                    self.global_step,
                    predictions[: self.samples_in_sample_table],
                    template_name,
                    prompts[: self.samples_in_sample_table],
                    pred_text[: self.samples_in_sample_table],
                    label_text[: self.samples_in_sample_table],
                )

        # Get EM for this batch
        return sum(pred_text[i] == label_text[i] for i in range(len(label_text))) / len(
            label_text
        )

    # ==================== TRAIN LOOP HELPERS ====================

    def _get_inner_training_loop(self):
        """
        Abstract method that defines how training batches are handled.
        This provides the extension point for custom gradient approaches.

        Returns:
            Function that handles individual training steps
        """

        def _inner_train(
            batch_idx: int,
            batch: dict[str, torch.Tensor],
            running_metrics: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            """
            Inner training loop for a single batch.

            Args:
                batch_idx (int): Index of the current batch.
                batch (dict[str, torch.Tensor]): The input batch.
                running_metrics (dict[str, torch.Tensor]): Accumulated metrics.
            Returns:
                Updated running metrics and gradients.
            """
            raise NotImplementedError("_inner_train must be implemented in subclass.")

        return _inner_train

    def _setup_validation(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Setup for validation loop.
        Returns:
            running_metrics: dict[str, torch.Tensor]: Initialized running metrics.
            running_metrics_per_template: dict[str, torch.Tensor]: Initialized running metrics per template.
        """
        self._model.eval()  # TODO: is this correct
        for m in (self.acc, self.bleu, self.squad, self.rouge, self.ppl):
            m.reset()
        # Initialize all grad metric keys upfront to avoid NCCL deadlock in distributed reduce
        if self._evaluate_gradients_in_val:
            running_metrics = {
                "grad/norms_mean": torch.tensor(0.0, device=self._device),
                "grad/norms_std": torch.tensor(0.0, device=self._device),
                "grad/cos_sims_mean": torch.tensor(0.0, device=self._device),
                "grad/cos_sims_std": torch.tensor(0.0, device=self._device),
                "grad/l2_dists_mean": torch.tensor(0.0, device=self._device),
                "grad/l2_dists_std": torch.tensor(0.0, device=self._device),
                "grad/variance": torch.tensor(0.0, device=self._device),
            }
        else:
            running_metrics = {}
        running_metrics_per_template: dict[
            str, dict[str, torch.Tensor | list[torch.Tensor] | torch.Tensor]
        ] = {"em": {}, "loss": {}, "num_tokens": {}, "grads": []}

        self.generator.setup(
            self.current_checkpoint_dir,
            self._tokenizer.pad_id,
            self._tokenizer.eos_id,
        )
        return running_metrics, running_metrics_per_template

    def _validation_log_batch(
        self,
        batch_idx: int,
        running_metrics: dict[str, torch.Tensor],
        running_metrics_per_template: dict[str, torch.Tensor],
        metrics_per_template: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Log batch-level information during validation.
        """

        # Log per template metrics
        def _init_metric(label: str):
            running_metrics_per_template[label].setdefault(
                template, torch.tensor(0.0, device=self._device)
            )

        def _add_to_metric(label: str, value: torch.Tensor):
            running_metrics_per_template[label][template] += value

        for template, num_tokens in metrics_per_template["num_tokens"].items():
            _init_metric("em"), _init_metric("loss"), _init_metric("num_tokens")  # type: ignore
            _add_to_metric("em", metrics_per_template["em"][template] * num_tokens)
            # Loss is already normalized
            _add_to_metric("loss", metrics_per_template["loss"][template])
            _add_to_metric("num_tokens", num_tokens)

        # Analyze the gradients (only on rank 0 to avoid redundant computation)
        if self._is_rank_zero and self._evaluate_gradients_in_val:
            gradient_metrics = self.calculate_gradient_metrics(
                metrics_per_template["grads"]
            )
            for key, value in gradient_metrics.items():
                running_metrics[key] = running_metrics[key] + value

        # Fill and log the sample table
        if self._is_rank_zero and wandb.run is not None and batch_idx == 0:
            for i in range(self.samples_in_sample_table):
                for rows in self.sample_table_data.values():
                    self.sample_table.add_data(*rows[i])

            self._metric_logger.log_dict(
                {"tables/sample_table": self.sample_table},
                step=self.global_step,
            )

        return running_metrics, running_metrics_per_template

    def calculate_gradient_metrics(
        self, grads_per_template: torch.Tensor
    ) -> dict[str, float]:
        mean_grad = grads_per_template.mean(dim=0, keepdim=True)
        grad_norms = grads_per_template.norm(dim=1)
        # Manual cosine similarity to avoid DTensor incompatibility with clamp_min_
        dot_product = (grads_per_template * mean_grad).sum(dim=1)
        grads_norm = grads_per_template.norm(dim=1)
        mean_norm = mean_grad.norm(dim=1).squeeze()
        cos_sims = dot_product / (grads_norm * mean_norm + 1e-8)
        l2_dists = torch.norm(grads_per_template - mean_grad, dim=1)

        # Manual std/var computation to avoid DTensor incompatibility
        grad_norms_mean = grad_norms.mean()
        grad_norms_std = ((grad_norms - grad_norms_mean).pow(2).mean()).sqrt()
        cos_sims_mean = cos_sims.mean()
        cos_sims_std = ((cos_sims - cos_sims_mean).pow(2).mean()).sqrt()
        l2_dists_mean = l2_dists.mean()
        l2_dists_std = ((l2_dists - l2_dists_mean).pow(2).mean()).sqrt()
        grad_variance = (
            (grads_per_template - grads_per_template.mean(dim=0, keepdim=True))
            .pow(2)
            .mean(dim=0)
        ).mean()

        gradient_metrics = {
            "grad/norms_mean": grad_norms_mean.item(),
            "grad/norms_std": grad_norms_std.item(),
            "grad/cos_sims_mean": cos_sims_mean.item(),
            "grad/cos_sims_std": cos_sims_std.item(),
            "grad/l2_dists_mean": l2_dists_mean.item(),
            "grad/l2_dists_std": l2_dists_std.item(),
            "grad/variance": grad_variance.item(),
        }
        del grads_per_template
        del mean_grad

        return gradient_metrics

    def _finalize_validation(
        self, running_metrics, running_metrics_per_template, is_test=False
    ) -> dict[str, float]:
        # Aggregate validation metrics across all ranks
        metrics = calculate_total_metrics(running_metrics)
        squad_metrics = self.squad.compute()
        # Validation metrics
        prefix = "test" if is_test else "val"
        log_dict = {
            f"{prefix}/accuracy": self.acc.compute().item(),
            f"{prefix}/ppl": self.ppl.compute().item(),
            # Generation metrics
            f"{prefix}/exact_match": squad_metrics["exact_match"].item(),
            f"{prefix}/f1": squad_metrics["f1"].item(),
            f"{prefix}/bleu": self.bleu.compute().item(),
            f"{prefix}/rougeL": self.rouge.compute()["rougeL_fmeasure"].item(),
        }
        for key, value in metrics.items():
            if key not in ["num_tokens"]:
                log_dict[f"{prefix}/{key}"] = value.item()

        # Normalize and log template metrics
        normalized_metrics_per_template, metrics_per_dataset = (
            normalize_per_template_metrics(running_metrics_per_template, prefix)
        )
        log_dict.update(normalized_metrics_per_template)
        log_dict.update(metrics_per_dataset)
        # The accuracy per template is calculated differently as we use the torchmetrics accumulators directly
        acc_per_dataset = {}
        for template, accuracy_metric in self.acc_per_template.items():
            acc = accuracy_metric.compute().item()
            log_dict[f"per_template/{prefix}_acc_{template}"] = acc
            dataset_name = template.split("_")[0]
            acc_per_dataset.setdefault(dataset_name, []).append(acc)

        for dataset_name, accs in acc_per_dataset.items():
            log_dict[f"per_dataset/{prefix}_acc_{dataset_name}"] = sum(accs) / len(accs)

        self._logger.info(f"Validation loss: {metrics['loss']:.4f}")
        if self._is_rank_zero:
            self._logger.info(log_dict)
            self._metric_logger.log_dict(
                log_dict,
                step=self.global_step,
            )

        self._model.train()
        return log_dict

    # ==================== GRADIENT HELPERS ====================
    def _get_gradients_and_metrics_per_template(
        self,
        template_grouped_batches: list[dict[str, torch.Tensor]],
        running_metrics: dict[str, torch.Tensor],
        batch_idx: int,
        should_calculate_val_metrics: bool = False,
        should_evaluate_gradients: bool = True,
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, dict[str, torch.Tensor | list[torch.Tensor] | torch.Tensor]],
    ]:
        """
        For single template batches we compute gradients and metrics per template,
        by doing the forward and backward pass for each template sequentially.
        This funtion is used in gradient training as well as in validation.

        template_grouped_batches: list[dict[str, torch.Tensor]]: List of batches, each which only one template
        running_metrics: dict[str, torch.Tensor]: Metrics accumulated so far
        batch_idx: int: Index of the current batch
        should_calculate_val_metrics: bool: Whether to calculate validation metrics
        should_evaluate_gradients: bool: Whether to calculate gradients (can be turned off for faster validation if not needed)

        Returns:
        template_metrics: list[dict[str, torch.Tensor]]: The metrics per template
        metrics_per_template: dict[str, dict[str, torch.Tensor | list[torch.Tensor] | torch.Tensor]]: The metrics per template, including gradients if should_evaluate_gradients is True
        """
        metrics_per_template: dict[
            str, dict[str, torch.Tensor | list[torch.Tensor] | torch.Tensor]
        ] = {"em": {}, "loss": {}, "num_tokens": {}, "grads": []}

        for single_template_batch in template_grouped_batches:
            templates = single_template_batch.pop("templates", None)
            utils.batch_to_device(single_template_batch, self._device)

            with self.context_parallel_manager(list(single_template_batch.values())):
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

                # Should only be used for metric calculation as we detached
                metrics_per_template["loss"][templates[0]] = (
                    current_loss.detach().clone()
                )
                metrics_per_template["num_tokens"][templates[0]] = current_num_tokens

                if should_calculate_val_metrics:
                    self.ppl.update(
                        logits,
                        single_template_batch["labels"],
                    )
                    predictions = torch.argmax(logits, axis=-1).view(-1)
                    mask = single_template_batch["labels"].view(-1).ne(-100)
                    # We keep track of the overall acc and the one per dataset
                    self.acc.update(
                        preds=predictions[mask],
                        target=single_template_batch["labels"].view(-1)[mask],
                    )
                    self.acc_per_template.setdefault(
                        templates[
                            0
                        ],  # we can take the first one as all templates in the batch are the same
                        initialize_acc(
                            self._model.tok_embeddings.weight.shape[0],
                            self._device,
                        ),
                    ).update(
                        preds=predictions[mask],
                        target=single_template_batch["labels"].view(-1)[mask],
                    )

                    metrics_per_template["em"][templates[0]] = self.generate(
                        single_template_batch, batch_idx, templates[0]
                    )

                if should_evaluate_gradients:
                    metrics_per_template["grads"].append(self._get_gradients())

                # We remove the gradients from the model to avoid accumulation across templates
                # We will reapply them later
                self._optimizer.zero_grad(set_to_none=True)

        current_metrics = calculate_single_template_batches_losses(
            metrics_per_template["loss"], metrics_per_template["num_tokens"]
        )

        for key, value in current_metrics.items():
            running_metrics[key] = (
                running_metrics.get(key, torch.tensor(0.0, device=self._device)) + value
            )

        if should_evaluate_gradients:
            metrics_per_template["grads"] = torch.stack(metrics_per_template["grads"])
        return running_metrics, metrics_per_template

    def _get_gradients(self) -> torch.Tensor:
        """We keep the gradients on GPU as the we need this for model training.
        Moving it for validation does not decrease the GPU memory, as we would still need it for training.
        """
        grads_per_parameter: list[torch.Tensor] = []
        for p in self._model.parameters():
            if p.grad is not None:
                grads_per_parameter.append(p.grad.detach().clone())
        return torch.cat([g.view(-1) for g in grads_per_parameter])

    # ==================== HELPERS ====================

    def save_checkpoint(self, curr_epoch: int, real_ckpt: bool = True) -> None:
        """
        Saves the current model and optimizer state to a checkpoint.
        Due to a hacky usage of the library we save the in between epoch checkpoints to 100 + max epochs. This makes saving ca. 10 seconds faster
        """
        epoch = curr_epoch if real_ckpt else self.total_epochs + 100
        self._checkpoint_client.save_checkpoint(
            model=self._model,
            optimizer=self._optimizer,
            training_progress=TrainingProgress(
                seed=self.seed,
                epochs_run=self.epochs_run,
                total_epochs=self.total_epochs,
                max_steps_per_epoch=self.max_steps_per_epoch,
                dataloader_state_dict=self._dataloader.state_dict(),
            ),
            epoch=epoch,
        )
        # After saving the checkpoint, we can safely update the current checkpoint directory
        self.current_checkpoint_dir = self._output_dir + f"/epoch_{epoch}"
        # To keep an overview of the fake checkpoints for failed runs we need to save an extra file indicating from which epoch the checkpoint was saved
        if not real_ckpt:
            with open(
                os.path.join(self.current_checkpoint_dir, "checkpoint_info.txt"), "w"
            ) as f:
                f.write(f"{curr_epoch}")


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


if __name__ == "__main__":
    print("Please, launch the recipe from loss_approach.py or gradient_approach.py!")
    sys.exit(1)
