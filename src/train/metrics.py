import os
import wandb
from torchmetrics.text import BLEUScore, Perplexity, ROUGEScore, SQuAD
import torch


class Metrics:
    """This class handles all metric computations and logging."""

    def __init__(self, cfg: DictConfig):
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

        # The current_checkpoint_dir is used for loading the model in generation.
        # It does not affect where the checkpoints are saved after the setup of
        # self._checkpoint_client (see above)
        self.current_checkpoint_dir = cfg.checkpointer.checkpoint_dir

        self.sanity_check_generation = cfg.sanity_check_generation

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

        if self._is_rank_zero:
            self._metric_logger = config.instantiate(self._metric_logger)
            # log config with parameter override
            self._metric_logger.log_config(cfg)

        self.acc = self.initialize_acc(
            self._model_module.tok_embeddings.weight.shape[0],
            self._device,
        )

    def reset_train_metrics(self):
        pass

    def log_train_step(self):
        # We collect the metrics to rank 0 and log from there
        total_metrics = calculate_total_metrics(running_metrics)

        if self._is_rank_zero:
            time_per_step = time.perf_counter() - t0
            log_dict = {
                "train/loss": total_metrics["loss"],
                "lr": get_lr(self._optimizer),
                "tokens_per_second_per_gpu": (
                    total_metrics["num_tokens"]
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
        running_metrics = {
            "grad/norms_mean": torch.tensor(0.0, device=self._device),
            "grad/norms_std": torch.tensor(0.0, device=self._device),
            "grad/cos_sims_mean": torch.tensor(0.0, device=self._device),
            "grad/cos_sims_std": torch.tensor(0.0, device=self._device),
            "grad/l2_dists_mean": torch.tensor(0.0, device=self._device),
            "grad/l2_dists_std": torch.tensor(0.0, device=self._device),
            "grad/variance": torch.tensor(0.0, device=self._device),
            "grad_metrics_count": torch.tensor(0.0, device=self._device),
        }
        t0 = time.perf_counter()

    def reset_validation_metrics(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Setup for validation loop.
        Returns:
            running_metrics: dict[str, torch.Tensor]: Initialized running metrics.
            running_metrics_per_template: dict[str, torch.Tensor]: Initialized running metrics per template.
        """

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
                "grad_metrics_count": torch.tensor(0.0, device=self._device),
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

    def log_validation_step(
        self,
        batch_idx: int,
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
        # Metrics over all gradients
        mean_grad = grads_per_template.mean(dim=0, keepdim=True)
        grad_norms = grads_per_template.norm(dim=1)
        grad_norms_mean = grad_norms.mean()
        grad_norms_std = grad_norms.std()
        del grad_norms
        cos_sims = torch.nn.functional.cosine_similarity(
            grads_per_template, mean_grad, dim=1
        )
        cos_sims_mean = cos_sims.mean()
        cos_sims_std = cos_sims.std()
        del cos_sims
        l2_dists = torch.norm(grads_per_template - mean_grad, dim=1)
        l2_dists_mean = l2_dists.mean()
        l2_dists_std = l2_dists.std()
        del l2_dists
        grad_variance = grads_per_template.var(dim=0).mean()

        # Metrics over gradients per parameter
        # zero_gradient_pct = 1.0 - grads_per_template.count_nonzero() / grads_per_template.numel()

        gradient_metrics = {
            "grad/norms_mean": grad_norms_mean.item(),
            "grad/norms_std": grad_norms_std.item(),
            "grad/cos_sims_mean": cos_sims_mean.item(),
            "grad/cos_sims_std": cos_sims_std.item(),
            "grad/l2_dists_mean": l2_dists_mean.item(),
            "grad/l2_dists_std": l2_dists_std.item(),
            "grad/variance": grad_variance.item(),
            # "grad/zero_gradient_pct": zero_gradient_pct,
        }
        del grads_per_template
        del mean_grad

        return gradient_metrics

    def finalize_validation(self) -> dict[str, float]:
        # Aggregate validation metrics across all ranks
        torch.distributed.all_reduce(running_metrics["num_tokens"])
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
        # self.acc_per_template has all templates over all datasets. Therefore we also save the acc_per_dataset by looking at only the templates of one dataset
        acc_per_dataset = {}
        for template, accuracy_metric in self.acc_per_template.items():
            acc = accuracy_metric.compute().item()
            log_dict[f"per_template/{prefix}_acc_{template}"] = acc
            dataset_name, template_name = template.split(";")
            acc_per_dataset.setdefault(dataset_name, {})[template_name] = acc

        # Main metrics:
        # - Average accuracy over all templates in one dataset: This doesnt need to be the same as accuracy computed from the overall acc metric as that one is token weighted and this one is template weighted
        # - Variance of that accuracy
        # - Max accuracy difference between templates in the same dataset to get a sense of worst case performance drop across templates in the same dataset
        dataset_accs = []
        dataset_acc_variances = []
        max_acc_diffs = []
        for dataset_name, accs in acc_per_dataset.items():
            dataset_acc = sum(accs.values()) / len(accs)
            dataset_acc_variance = sum(
                (acc - dataset_acc) ** 2 for acc in accs.values()
            ) / len(accs)
            max_acc_diff = max(accs.values()) - min(accs.values())
            log_dict[f"per_dataset/{prefix}_acc_{dataset_name}"] = dataset_acc
            log_dict[f"per_dataset/{prefix}_acc_variance_{dataset_name}"] = (
                dataset_acc_variance
            )
            log_dict[f"per_dataset/{prefix}_acc_max_diff_{dataset_name}"] = max_acc_diff
            dataset_accs.append(dataset_acc)
            dataset_acc_variances.append(dataset_acc_variance)
            max_acc_diffs.append(max_acc_diff)

        log_dict[f"{prefix}/acc_mean_across_datasets"] = sum(dataset_accs) / len(
            dataset_accs
        )
        log_dict[f"{prefix}/acc_variance_mean_across_datasets"] = sum(
            dataset_acc_variances
        ) / len(dataset_acc_variances)
        log_dict[f"{prefix}/acc_max_diff_mean_across_datasets"] = sum(
            max_acc_diffs
        ) / len(max_acc_diffs)

        self._logger.info(f"Validation loss: {metrics['loss']:.4f}")
        if self._is_rank_zero:
            self._logger.info(log_dict)
            self._metric_logger.log_dict(
                log_dict,
                step=self.global_step,
            )

        return log_dict

    def log_step_metrics(self, loss, logits):
        metrics_per_template: dict[
            str, dict[str, torch.Tensor | list[torch.Tensor] | torch.Tensor]
        ] = {"em": {}, "loss": {}, "num_tokens": {}, "grads": []}
        # Should only be used for metric calculation as we detached
        metrics_per_template["loss"][templates[0]] = loss.detach().clone()
        metrics_per_template["num_tokens"][templates[0]] = current_num_tokens

        if should_calculate_val_metrics:
            self.ppl.update(
                logits,
                labels,
            )
            predictions = torch.argmax(logits, axis=-1).view(-1)
            mask = labels.view(-1).ne(-100)
            # We keep track of the overall acc and the one per dataset
            self.acc.update(
                preds=predictions[mask],
                target=labels.view(-1)[mask],
            )
            self.acc_per_template.setdefault(
                templates[
                    0
                ],  # we can take the first one as all templates in the batch are the same
                initialize_acc(
                    self._model_module.tok_embeddings.weight.shape[0],
                    self._device,
                ),
            ).update(
                preds=predictions[mask],
                target=labels.view(-1)[mask],
            )

            metrics_per_template["em"][templates[0]] = self.generate(
                single_template_batch, batch_idx, templates[0]
            )

        if should_evaluate_gradients:
            metrics_per_template["grads"].append(self._get_gradients())

        # We remove the gradients from the model to avoid accumulation across templates
        # We will reapply them later
        self._optimizer.zero_grad(set_to_none=True)

    def log_big_batch_metrics(self):
        current_metrics = self.calculate_single_template_batches_losses(
            metrics_per_template["loss"], metrics_per_template["num_tokens"]
        )

        for key, value in current_metrics.items():
            running_metrics[key] = (
                running_metrics.get(key, torch.tensor(0.0, device=self._device)) + value
            )

        if should_evaluate_gradients:
            metrics_per_template["grads"] = torch.stack(metrics_per_template["grads"])
            gradient_metrics = self.calculate_gradient_metrics(
                metrics_per_template["grads"]
            )
            for key, value in gradient_metrics.items():
                running_metrics[key] = running_metrics[key] + value
            running_metrics["grad_metrics_count"] = (
                running_metrics["grad_metrics_count"] + 1
            )
