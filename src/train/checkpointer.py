import copy
import json
import os
import shutil
from glob import glob
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torchtune.training.checkpointing._checkpoint_client import CheckpointClient, TrainingProgress


class Checkpointer:
    def __init__(self, cfg: DictConfig, logger, seed: int):
        self._checkpoint_client = CheckpointClient(cfg)
        self._logger = logger
        self.seed = seed

        # The current_checkpoint_dir is used for loading the model in generation.
        # It does not affect where the checkpoints are saved after the setup of
        # self._checkpoint_client (see above)
        self.current_checkpoint_dir = cfg.checkpointer.checkpoint_dir
        self._base_checkpoint = cfg.checkpointer.checkpoint_dir
        self._output_dir = cfg.checkpointer.output_dir
        self._cfg = cfg
        self._prev_training_state_path: str | None = None
        self._best_checkpoint_dir: str | None = None
        self._best_metric_value: float | None = None

    def _is_better(self, new_value: float, old_value: float) -> bool:
        comparator = self._cfg.get("checkpoint_selection_comparator", "greater")
        if comparator == "greater":
            return new_value > old_value
        if comparator == "less":
            return new_value < old_value
        raise ValueError(f"Invalid checkpoint selection comparator: {comparator}")

    def _restore_best_from_existing_checkpoints(self) -> None:
        """Scans existing step checkpoints to restore _best_checkpoint_dir after a resume."""
        metric_key = self._cfg.get("checkpoint_selection_metric")
        if not metric_key:
            return
        for checkpoint_dir in glob(os.path.join(self._output_dir, "step_*")):
            metrics_path = os.path.join(checkpoint_dir, "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    metrics = json.load(f)
                value = metrics.get(metric_key)
                if value is not None:
                    if self._best_metric_value is None or self._is_better(float(value), self._best_metric_value):
                        self._best_metric_value = float(value)
                        self._best_checkpoint_dir = checkpoint_dir

    def _cleanup_old_checkpoints(self, last_dir: str) -> None:
        """Deletes step checkpoints that are neither the last nor the best."""
        if self._best_checkpoint_dir is None:
            return
        keep = {os.path.realpath(last_dir), os.path.realpath(self._best_checkpoint_dir)}
        for checkpoint_dir in glob(os.path.join(self._output_dir, "step_*")):
            if os.path.realpath(checkpoint_dir) not in keep:
                try:
                    shutil.rmtree(checkpoint_dir)
                    self._logger.info(f"Deleted old checkpoint: {checkpoint_dir}")
                except FileNotFoundError:
                    pass

    def _find_last_checkpoint_dir(self) -> str | None:
        """Returns the step_N directory with the highest step number in output_dir, or None if none exist."""
        dirs = self._find_sorted_checkpoint_dirs()
        return dirs[0] if dirs else None

    def _find_sorted_checkpoint_dirs(self) -> list[str]:
        """Returns all step_N directories sorted by step number descending."""
        checkpoint_dirs = glob(os.path.join(self._output_dir, "step_*"))
        return sorted(checkpoint_dirs, key=lambda x: int(x.split("step_")[-1]), reverse=True)

    def save_training_state(
        self,
        optimizer: torch.optim.Optimizer,
        global_step: int,
        is_rank_zero: bool,
    ) -> None:
        """Saves optimizer state and global_step alongside the current model checkpoint.
        Deletes the previous training_state.pt to keep disk usage bounded."""
        if not is_rank_zero:
            return
        save_path = os.path.join(self.current_checkpoint_dir, "training_state.pt")
        torch.save({"global_step": global_step, "optimizer": optimizer.state_dict()}, save_path)
        self._logger.info(f"Saved training state to {save_path}")
        if self._prev_training_state_path and os.path.exists(self._prev_training_state_path):
            os.remove(self._prev_training_state_path)
            self._logger.info(f"Removed previous training state: {self._prev_training_state_path}")
        self._prev_training_state_path = save_path

    def load_checkpoint(self) -> dict[str, Any]:
        """
        Loads the checkpoint dict based on the provided configuration.
        If ``run_test`` is False or ``test_base_model`` is True, it loads the base checkpoint.
        Otherwise, it attempts to load the checkpoint from the output directory.
        It checks for the existence of a config.json file in the output directory to determine if
        it should load from there or look for epoch checkpoints. It then updates the checkpoint
        client to point to the correct checkpoint directory for loading the model.
        """
        # Resume training from the latest saved checkpoint, falling back to older ones on failure
        if self._cfg.get("resume_from_checkpoint", False) and not self._cfg.run_test:
            checkpoint_dirs = self._find_sorted_checkpoint_dirs()
            if not checkpoint_dirs:
                self._logger.warning(
                    f"resume_from_checkpoint=True but no step checkpoints found in {self._output_dir}. Starting from scratch."
                )
                # Prevent the checkpoint client from requesting recipe state when loading the base model
                self._checkpoint_client._resume_from_checkpoint = False
                self._checkpoint_client._checkpointer = None
            else:
                for checkpoint_dir in checkpoint_dirs:
                    try:
                        self._logger.info(f"Resuming training from checkpoint: {checkpoint_dir}")
                        self.current_checkpoint_dir = checkpoint_dir
                        self._point_checkpoint_client_to(checkpoint_dir)
                        checkpoint_dict = self._checkpoint_client.load_base_checkpoint()
                        training_state_path = os.path.join(checkpoint_dir, "training_state.pt")
                        dir_name = os.path.basename(checkpoint_dir)
                        inferred_step = int(dir_name.split("step_")[-1]) if dir_name.startswith("step_") else 0
                        if os.path.exists(training_state_path):
                            training_state = torch.load(training_state_path, map_location="cpu", weights_only=False)
                            checkpoint_dict["global_step"] = training_state.get("global_step", inferred_step)
                            if "optimizer" in training_state:
                                checkpoint_dict["optimizer"] = training_state["optimizer"]
                            self._logger.info(f"Restoring global_step={checkpoint_dict['global_step']}")
                        else:
                            checkpoint_dict["global_step"] = inferred_step
                            self._logger.warning(
                                f"No training_state.pt in {checkpoint_dir}; optimizer state not restored. "
                                f"Inferred global_step={inferred_step} from directory name."
                            )
                        self._restore_best_from_existing_checkpoints()
                        return checkpoint_dict
                    except Exception as e:
                        self._logger.warning(f"Failed to load checkpoint {checkpoint_dir}: {e}. Trying next checkpoint.")
                        # Reset client state so the next attempt starts clean
                        self._checkpoint_client._checkpointer = None
                self._logger.warning("All step checkpoints failed to load. Starting from scratch.")
                self._checkpoint_client._resume_from_checkpoint = False
                self._checkpoint_client._checkpointer = None

        # Default case we just load the base model
        if not self._cfg.run_test or self._cfg.test_base_model:
            self._logger.info(f"Loading base checkpoint. From {self._checkpoint_client._cfg.checkpointer.checkpoint_dir}")
            return self._checkpoint_client.load_base_checkpoint()

        checkpoint_dir = Checkpointer.find_checkpoint_dir(
            self._output_dir,
            self._cfg.checkpoint_type,
            self._cfg.get("checkpoint_selection_metric"),
            self._cfg.get("checkpoint_selection_comparator", "greater"),
        )
        # We need to change 3 directories for testing:
        # - self.current_checkpoint_dir: For loading the model in generation
        # - self._checkpoint_client.checkpoint_dir: For loading the model for teacher-forcing validation
        # - self._checkpoint_client.output_dir: To prevent errors where the checkpoint- and output dir are the same
        self.current_checkpoint_dir = checkpoint_dir
        self._point_checkpoint_client_to(checkpoint_dir)
        self._checkpoint_client._cfg.checkpointer.output_dir = self._output_dir + "_test"
        try:
            self._logger.info(f"Loading checkpoint from {checkpoint_dir} for testing from {checkpoint_dir}")
            return self._checkpoint_client.load_base_checkpoint()
        except Exception as e:
            raise RuntimeError(
                f"Failed to load checkpoint from {checkpoint_dir}. Make sure the checkpoint directory is correct"
                f"and contains a valid checkpoint: {e}."
            ) from e

    def _point_checkpoint_client_to(self, checkpoint_dir: str) -> None:
        """Updates the checkpoint client config to load from checkpoint_dir.

        Torchtune reshards on save (e.g. 4 GPUs → 4 shard files), so the saved
        checkpoint will have different file names than the original base-model config.
        We scan the directory for actual safetensors files and update checkpoint_files
        accordingly, then reset the cached _checkpointer so it is rebuilt with the new config.
        """
        safetensor_files = sorted(f for f in os.listdir(checkpoint_dir) if f.endswith(".safetensors") and "adapter" not in f)
        self._checkpoint_client._cfg.checkpointer.checkpoint_dir = checkpoint_dir
        self._checkpoint_client._cfg.checkpointer.checkpoint_files = OmegaConf.create(safetensor_files)
        # Reset the cached checkpointer so it is rebuilt with the updated config.
        # Disable recipe_state.pt requirement — we always manage training state via training_state.pt.
        self._checkpoint_client._checkpointer = None
        self._checkpoint_client._resume_from_checkpoint = False

    @staticmethod
    def find_checkpoint_dir(
        output_dir: str,
        checkpoint_type: str,
        checkpoint_selection_metric: str | None = None,
        checkpoint_selection_comparator: str = "greater",
    ) -> str:
        """Return the step checkpoint directory in output_dir matching checkpoint_type."""
        if checkpoint_type not in ["last", "best"] and not checkpoint_type.startswith("step"):
            raise ValueError(
                f"Invalid checkpoint type: {checkpoint_type}. Must be one of ['last', 'best', 'step_X']"
                "where X is the global step number."
            )

        if checkpoint_type.startswith("step"):
            if os.path.exists(os.path.join(output_dir, checkpoint_type, "config.json")):
                return os.path.join(output_dir, checkpoint_type)
            raise ValueError(
                f"Checkpoint directory for step checkpoint {checkpoint_type} does not exist: "
                f"{os.path.join(output_dir, checkpoint_type)}"
            )

        checkpoint_dirs = glob(os.path.join(output_dir, "step_*"))
        if len(checkpoint_dirs) == 1:
            return checkpoint_dirs[0]
        if not checkpoint_dirs:
            raise ValueError(f"No step_* checkpoint directories found in {output_dir}.")
        if checkpoint_type == "last":
            return max(checkpoint_dirs, key=lambda x: int(x.split("step_")[-1]))

        # best: rank by checkpoint_selection_metric in metrics.json
        if checkpoint_selection_metric is None:
            raise ValueError("checkpoint_selection_metric must be set when checkpoint_type == 'best'.")
        checkpoint_performance = []
        for checkpoint_dir in checkpoint_dirs:
            if os.path.exists(os.path.join(checkpoint_dir, "metrics.json")):
                with open(os.path.join(checkpoint_dir, "metrics.json"), "r") as f:
                    metrics = json.load(f)
                checkpoint_performance.append((checkpoint_dir, metrics.get(checkpoint_selection_metric, 0)))
        if checkpoint_performance:
            if checkpoint_selection_comparator == "greater":
                return max(checkpoint_performance, key=lambda x: x[1])[0]
            elif checkpoint_selection_comparator == "less":
                return min(checkpoint_performance, key=lambda x: x[1])[0]
            else:
                raise ValueError(f"Invalid checkpoint selection comparator: {checkpoint_selection_comparator}.")
        raise ValueError(f"No checkpoint directories with metrics found in {output_dir}. Cannot load best checkpoint.")

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        dataloader_state_dict: dict[str, Any],
        epoch: int,
        global_step: int,
        adapter_config: dict | None = None,
    ) -> None:
        """
        Saves the current model and optimizer state to a checkpoint. Saves it based on the global step.
        """
        adapter_config_copy = copy.deepcopy(adapter_config) if adapter_config is not None else None
        self._checkpoint_client.save_checkpoint(
            model=model,
            optimizer=optimizer,
            training_progress=TrainingProgress(
                seed=self.seed,
                epochs_run=epoch,
                total_epochs=self._cfg.epochs,
                max_steps_per_epoch=self._cfg.max_steps_per_epoch,
                dataloader_state_dict=dataloader_state_dict,
                steps_run=global_step,
            ),
            epoch=epoch,
            dir_prefix="step",
            adapter_config=adapter_config_copy,
        )
        # After saving the checkpoint, we can safely update the current checkpoint directory
        self.current_checkpoint_dir = self._output_dir + f"/step_{global_step}"
        # Reset the checkpoint client to source metadata from the base model, so that deleting
        # old step checkpoints doesn't corrupt config.json in subsequent saves.
        self._point_checkpoint_client_to(self._base_checkpoint)

    def prepare_for_post_training_test(self) -> dict[str, Any]:
        """Selects the best/last checkpoint and loads it for post-training testing.

        Updates current_checkpoint_dir so that save_checkpoint_metrics writes to the right place.
        Returns the checkpoint dict (same format as load_checkpoint).
        """
        checkpoint_dir = Checkpointer.find_checkpoint_dir(
            self._output_dir,
            self._cfg.checkpoint_type,
            self._cfg.get("checkpoint_selection_metric"),
            self._cfg.get("checkpoint_selection_comparator", "greater"),
        )
        self._logger.info(f"Post-training test: loading checkpoint from {checkpoint_dir}")
        self.current_checkpoint_dir = checkpoint_dir
        orig_dir = self._checkpoint_client._cfg.checkpointer.checkpoint_dir
        orig_files = list(self._checkpoint_client._cfg.checkpointer.checkpoint_files)
        self._point_checkpoint_client_to(checkpoint_dir)
        try:
            checkpoint_dict = self._checkpoint_client.load_base_checkpoint()
        finally:
            self._checkpoint_client._cfg.checkpointer.checkpoint_dir = orig_dir
            self._checkpoint_client._cfg.checkpointer.checkpoint_files = OmegaConf.create(orig_files)
            self._checkpoint_client._checkpointer = None
        return checkpoint_dict

    def save_checkpoint_metrics(
        self, log_dict: dict[str, Any], prediction_data: dict[str, Any], val_mode: str, test_on_val_data: bool
    ) -> None:
        """
        Saves the current metrics to a checkpoint. This is useful for keeping track of the best checkpoint.
        """

        def save(metric_filename: str, prediction_data_filename: str) -> None:
            self._logger.info(
                f"Saving checkpoint metrics {self.current_checkpoint_dir} and {metric_filename} + {prediction_data_filename}"
            )
            with open(os.path.join(self.current_checkpoint_dir, metric_filename), "w") as f:
                json.dump(log_dict, f)
            with open(os.path.join(self.current_checkpoint_dir, prediction_data_filename), "w") as f:
                json.dump(prediction_data, f)

        # If we are currently testing the model we want to save for sure
        if val_mode == "test":
            # Suffix non-default template modes so e.g. a majority-template test does not overwrite the "all" results
            template_mode = self._cfg.get("eval_template_mode", "all")
            suffix = "" if template_mode == "all" else f"_{template_mode}"
            metric_filename = f"test_on_val_metrics{suffix}.json" if test_on_val_data else f"test_metrics{suffix}.json"
            prediction_data_filename = (
                f"test_on_val_prediction_data{suffix}.json" if test_on_val_data else f"test_prediction_data{suffix}.json"
            )
            save(metric_filename, prediction_data_filename)
        # Otherwise we only want to save after validation in training. We do not want to save into the base model checkpoint
        elif self.current_checkpoint_dir != self._base_checkpoint:
            metric_filename = "metrics.json"
            prediction_data_filename = "prediction_data.json"
            save(metric_filename, prediction_data_filename)

    def delete_old_checkpoints_and_check_early_stop(self, log_dict: dict[str, Any]) -> bool:
        if self.current_checkpoint_dir == self._base_checkpoint:
            return (
                True  # We don't want to delete checkpoints or check for early stopping if we are still in the base checkpoint
            )
        metric_key = self._cfg.get("checkpoint_selection_metric")
        metric_value = log_dict.get(metric_key) if metric_key else None
        better_than_best = True
        if metric_value is not None:
            better_than_best = self._best_metric_value is None or self._is_better(float(metric_value), self._best_metric_value)
            if better_than_best:
                self._best_metric_value = float(metric_value)
                self._best_checkpoint_dir = self.current_checkpoint_dir
            self._cleanup_old_checkpoints(self.current_checkpoint_dir)

        return better_than_best
