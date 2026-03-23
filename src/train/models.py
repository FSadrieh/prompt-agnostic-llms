"""File for defining the model arguments. Update if you want a new model."""

import os
from typing import Any

from omegaconf import DictConfig, OmegaConf


class Model:
    """Class for handling model-specific logic, such as loading and checkpointing."""

    def __init__(self, cfg: DictConfig):
        self.run_test = cfg.get("run_test", False)
        self.test_base_model = cfg.get("test_base_model", False)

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

    def setup(self):
        checkpoint_dict = self._load_checkpoint_dict(
            self.run_test, self.test_base_model
        )
        self._model = self._setup_model(
            cfg_model=cfg.model,
            enable_activation_checkpointing=self._enable_activation_checkpointing,
            enable_activation_offloading=self._enable_activation_offloading,
            activation_offloading_use_streams=self._activation_offloading_use_streams,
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

    @property
    def _model_module(self) -> nn.Module:
        """Return the underlying model, regardless of whether DDP wrapping is active."""
        return self._model.module if isinstance(self._model, DDP) else self._model


# Model-specific configurations
def get_model_cfg(model_name: str, project_dir: str) -> dict:
    """Retrieve model-specific configuration."""
    model_dir = os.path.join(project_dir, "base_models")
    models = {
        "Llama-1B": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": f"{model_dir}/Llama-3.2-1B/original/tokenizer.model",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.llama3_2.llama3_2_1b",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Llama-3.2-1B-Instruct",
                "checkpoint_files": ["model.safetensors"],
                "model_type": "LLAMA3_2",
            },
        },
        "Llama-3B": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": f"{model_dir}/Llama-3.2-3B-Instruct/original/tokenizer.model",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.llama3_2.llama3_2_3b",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Llama-3.2-3B-Instruct",
                "checkpoint_files": [
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ],
                "model_type": "LLAMA3_2",
            },
        },
        "Qwen-1B": {
            "tokenizer": {
                "_component_": "torchtune.models.qwen3.qwen3_tokenizer",
                "path": f"{model_dir}/Qwen3-1.7B/vocab.json",
                "merges_file": f"{model_dir}/Qwen3-1.7B/merges.txt",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.qwen3.qwen3_1_7b_instruct",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Qwen3-1.7B",
                "checkpoint_files": [
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ],
                "model_type": "QWEN3",
            },
        },
    }
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not found in registry.")
    return models[model_name]


def merge_model_config(base_cfg: DictConfig) -> DictConfig:
    """Merge base configuration with model-specific overrides."""
    model_cfg = get_model_cfg(base_cfg.get("model_name"), base_cfg.get("project_dir"))
    model_cfg = OmegaConf.create(model_cfg)
    return OmegaConf.merge(base_cfg, model_cfg)
