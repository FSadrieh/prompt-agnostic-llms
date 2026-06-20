import time
from collections import defaultdict, deque

import torch
from torchmetrics import Accuracy
from torchmetrics.text import BLEUScore, Perplexity, ROUGEScore, SQuAD
from torchtune import training

from src.data.tokenizer import BaseTokenizer
from src.train.checkpointer import Checkpointer
from src.train.generate import Generator
from src.train.prob_utils import (
    pairwise_cosine_margin_per_example,
    pairwise_cosine_sim_per_example,
    per_example_avg_probs,
    pool_logits_gen,
)


class Metrics:
    """Class to handle all metrics calculation and logging during training and evaluation.

    Also calls the generate function to get the generate metrics."""

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        is_rank_zero: bool,
        world_size: int,
        user_logger,
        log_peak_memory_stats: bool,
        generator_args: dict,
        checkpointer: Checkpointer,
        is_single_training: bool,
        patience: int,
        calculate_js_div_and_hidden_sim: bool = False,
    ):
        self._device = device
        self._dtype = dtype
        self._is_rank_zero = is_rank_zero
        self._world_size = world_size
        # The metric logger is the one where we log the metrics (wandb). The user logger shows things in the console.
        self._metric_logger = None
        self._user_logger = user_logger
        self._num_classes = None
        self._log_peak_memory_stats = log_peak_memory_stats
        self._checkpointer = checkpointer
        self._patience = patience
        self._running_patience = patience

        # Metrics
        self._acc = None
        self._acc_per_template = {}
        self._squad = SQuAD(
            dist_sync_on_step=True,
        ).to(self._device)
        self._rouge = ROUGEScore(
            rouge_keys=("rougeL",),
            dist_sync_on_step=True,
        ).to(self._device)
        self._bleu = BLEUScore(
            dist_sync_on_step=True,
        ).to(self._device)
        self._ppl = Perplexity(ignore_index=-100, dist_sync_on_step=False, sync_on_compute=False).to(self._device)
        self._initialize_single_batch_metrics()
        self._gradient_metrics = {}
        self._running_metrics = defaultdict(lambda: torch.tensor(0.0, device=self._device))
        self._running_metrics_per_template = {}
        self._loss_window = deque(maxlen=50)

        # Generator args
        self._generator = Generator(**generator_args)

        self._should_calculate_val_metrics = False
        self._is_single_training = is_single_training
        self._calculate_js_div_and_hidden_sim = calculate_js_div_and_hidden_sim

    def setup(self, num_classes: int, tokenizer: BaseTokenizer, metric_logger):
        self._num_classes = num_classes
        self._acc = self._initialize_acc()
        self._metric_logger = metric_logger
        self._tokenizer = tokenizer

        self._generator.setup_tokenizer(tokenizer)

    # PER-STEP LOGGING

    def log_single_batch_metrics(
        self,
        single_template_batch: dict[str, torch.Tensor],
        templates: list[str],
        logits: torch.Tensor,
        current_loss: torch.Tensor,
        current_num_tokens: int,
        pooled_hidden_lm: torch.Tensor,
        pooled_hidden_gen: torch.Tensor,
    ) -> None:
        dataset_name, template_name, _ = templates[0].split(";")
        dataset_template = f"{dataset_name};{template_name}"
        # Should only be used for metric calculation as we detached
        self._single_batch_metrics["loss"][dataset_template] = current_loss.detach().clone()
        self._single_batch_metrics["num_tokens"][dataset_template] = current_num_tokens

        if self._should_calculate_val_metrics:
            self._log_validation_single_batch(
                single_template_batch, templates, dataset_template, logits, pooled_hidden_lm, pooled_hidden_gen
            )

    def log_batch_metrics(self) -> None:
        current_metrics = calculate_single_template_batches_losses(
            self._single_batch_metrics["loss"], self._single_batch_metrics["num_tokens"]
        )
        current_metrics.update(self._gradient_metrics)
        self._gradient_metrics = {}
        for key, value in current_metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().clone()
            else:
                value = torch.tensor(value, device=self._device)
            self._running_metrics[key] += value
        if self._should_calculate_val_metrics:
            self._log_validation_batch()
        self._initialize_single_batch_metrics()

    def log_baseline_step_metrics(self, log_losses: dict[str, torch.Tensor]) -> None:
        for key, value in log_losses.items():
            self._running_metrics[key] += value.detach().clone()

    # TRAINING METRICS

    def setup_training_metrics(self):
        self._running_metrics = defaultdict(lambda: torch.tensor(0.0, device=self._device))
        self._initialize_single_batch_metrics()
        self._t0 = time.perf_counter()
        self._loss_window.clear()

    def log_step_metrics(self, global_step: int, grad_norm: float | None, lr: float) -> None:
        # We collect the metrics to rank 0 and log from there
        total_metrics = calculate_total_metrics(self._running_metrics)
        current_loss = float(total_metrics["loss"].item())
        self._loss_window.append(current_loss)

        if self._is_rank_zero:
            time_per_step = time.perf_counter() - self._t0
            log_dict = {
                "train/loss": total_metrics["loss"],
                "train/loss_ma50": sum(self._loss_window) / len(self._loss_window),
                "lr": lr,
                "tokens_per_second_per_gpu": (total_metrics["num_tokens"]) / (time_per_step * self._world_size),
            }
            for key, value in total_metrics.items():
                if key not in ["num_tokens", "loss"]:
                    log_dict[f"train/{key}"] = value
            if self._log_peak_memory_stats:
                log_dict.update(training.get_memory_stats(device=self._device))
            if grad_norm is not None:
                log_dict.update({"grad_norm": grad_norm})
            self._metric_logger.log_dict(
                log_dict,
                step=global_step,
            )

        self._running_metrics = defaultdict(lambda: torch.tensor(0.0, device=self._device))
        self._t0 = time.perf_counter()

    # VALIDATION METRICS

    def setup_validation_metrics(self, val_mode: str, test_on_val_data: bool) -> None:
        for m in (self._acc, self._bleu, self._squad, self._rouge, self._ppl):
            m.reset()
        self._generator.setup_model(self._checkpointer.current_checkpoint_dir)
        self._running_metrics = defaultdict(lambda: torch.tensor(0.0, device=self._device))
        self._initialize_single_batch_metrics()
        self._running_metrics_per_template = {}
        self._running_js_div_gen: dict[str, dict[str, float]] = {}
        self._running_js_div_lm: dict[str, dict[str, float]] = {}
        self._running_hidden_sim_gen: dict[str, dict[str, float]] = {}
        self._running_hidden_sim_lm: dict[str, dict[str, float]] = {}
        self._running_hidden_sim_margin_gen: dict[str, dict[str, float]] = {}
        self._running_hidden_sim_margin_lm: dict[str, dict[str, float]] = {}
        self._should_calculate_val_metrics = True
        self._val_mode = val_mode
        self._test_on_val_data = test_on_val_data
        self._acc_per_template = {}
        self._rougeL_per_template = {}
        self._rank_acc_per_template = {}
        self._prediction_data = {}

    def _log_validation_single_batch(
        self,
        single_template_batch: dict[str, torch.Tensor],
        templates: list[str],
        dataset_template: str,
        logits: torch.Tensor,
        pooled_hidden_lm: torch.Tensor,
        pooled_hidden_gen: torch.Tensor,
    ):
        labels = single_template_batch["labels"]
        self._ppl.update(
            logits,
            labels,
        )
        predictions = torch.argmax(logits, axis=-1).view(-1)
        mask = labels.view(-1).ne(-100)
        # We keep track of the overall acc and the one per dataset
        self._acc.update(
            preds=predictions[mask],
            target=labels.view(-1)[mask],
        )
        if dataset_template not in self._acc_per_template:
            self._acc_per_template[dataset_template] = self._initialize_acc()
        self._acc_per_template[dataset_template].update(
            preds=predictions[mask],
            target=labels.view(-1)[mask],
        )

        if self._calculate_js_div_and_hidden_sim:
            answer_mask = labels != -100
            lm_probs = per_example_avg_probs(
                logits.detach().view(-1, logits.size(-1))[answer_mask.view(-1)].float(),
                answer_mask.sum(dim=1),
                labels.size(0),
            ).cpu()
            gen_probs = pool_logits_gen(logits, labels, -100).cpu()
            self._single_batch_metrics["per_example_probs_lm"][dataset_template] = lm_probs
            self._single_batch_metrics["per_example_probs_gen"][dataset_template] = gen_probs
            self._single_batch_metrics["per_example_hidden_lm"][dataset_template] = pooled_hidden_lm.float().cpu()
            self._single_batch_metrics["per_example_hidden_gen"][dataset_template] = pooled_hidden_gen.float().cpu()
            self._single_batch_metrics["example_ids"][dataset_template] = [t.split(";")[2] for t in templates]

        self._log_generation_metrics(single_template_batch, templates, dataset_template)
        if self._val_mode == "test" and not self._test_on_val_data:
            self._log_rank_classification_metrics(single_template_batch, templates, dataset_template)

    def _log_generation_metrics(
        self,
        single_template_batch: dict[str, torch.Tensor],
        templates: list[str],
        dataset_template: str,
    ):
        prompts = single_template_batch["prompt"]
        labels = single_template_batch["generation_label"]
        pred_text, label_text = self._generator.generate(prompts, labels, labels.shape[1])
        prompt_texts = [self._tokenizer.decode(prompt.tolist()) for prompt in prompts]
        _per_example_rouge = ROUGEScore(rouge_keys=("rougeL",)).to(self._device)
        for i, template in enumerate(templates):
            # Note the only thing different will be the example_id
            dataset_name, template_name, example_id = template.split(";")
            em = int(pred_text[i].lower() == label_text[i].lower())
            _per_example_rouge.reset()
            _per_example_rouge.update(preds=[pred_text[i]], target=[label_text[i]])
            rouge_l = _per_example_rouge.compute()["rougeL_fmeasure"].item()
            self._prediction_data.setdefault(dataset_name, {}).setdefault(template_name, {})[example_id] = {
                "response": pred_text[i],
                "label": label_text[i],
                "prompt": prompt_texts[i],
                "em": em,
                "rougeL": rouge_l,
            }
        # Get it into the squad format
        squad_label = [{"id": str(i), "answers": {"text": [text], "answer_start": [0]}} for i, text in enumerate(label_text)]
        squad_pred = [{"id": str(i), "prediction_text": text} for i, text in enumerate(pred_text)]

        self._squad.update(preds=squad_pred, target=squad_label)
        self._single_batch_metrics["em"][dataset_template] = sum(
            pred_text[i].lower() == label_text[i].lower() for i in range(len(label_text))
        ) / len(label_text)
        for i, pred in enumerate(pred_text):
            self._bleu.update(preds=[pred], target=[[label_text[i]]])
        self._rouge.update(preds=pred_text, target=label_text)
        if dataset_template not in self._rougeL_per_template:
            self._rougeL_per_template[dataset_template] = ROUGEScore(rouge_keys=("rougeL",), dist_sync_on_step=True).to(
                self._device
            )
        self._rougeL_per_template[dataset_template].update(preds=pred_text, target=label_text)

    def _log_rank_classification_metrics(
        self,
        single_template_batch: dict[str, torch.Tensor],
        templates: list[str],
        dataset_template: str,
    ):
        answer_choices_tokens = single_template_batch["answer_choices_tokens"]  # [B, N, L]
        prompt = single_template_batch["prompt"]  # [B, prompt_len]
        correct_idx = single_template_batch["correct_choice_idx"]  # [B]

        scores = self._generator.score_choices(answer_choices_tokens, prompt)  # [B, N]
        predicted_idx = scores.argmax(dim=-1)  # [B]

        accuracy = (predicted_idx == correct_idx).float()
        self._single_batch_metrics["rank_acc"][dataset_template] = accuracy.mean().item()

        for i, template in enumerate(templates):
            dataset_name, template_name, example_id = template.split(";")
            entry = self._prediction_data.get(dataset_name, {}).get(template_name, {}).get(example_id)
            if entry is not None:
                entry["rank_correct"] = accuracy[i].item()
                pred_choice_tokens = answer_choices_tokens[i, predicted_idx[i].item()].tolist()
                entry["rank_predicted_text"] = self._tokenizer.decode(
                    [t for t in pred_choice_tokens if t != self._tokenizer.pad_id]
                )[len(entry["prompt"]) :]

    def _log_validation_batch(
        self,
    ):
        # Log per template metrics
        def _init_metric(label: str):
            self._running_metrics_per_template.setdefault(label, {})
            self._running_metrics_per_template[label].setdefault(template, torch.tensor(0.0, device=self._device))

        def _add_to_metric(label: str, value: torch.Tensor):
            self._running_metrics_per_template[label][template] += value

        for template, num_tokens in self._single_batch_metrics["num_tokens"].items():
            _init_metric("em"), _init_metric("loss"), _init_metric("num_tokens")  # type: ignore
            _add_to_metric("em", self._single_batch_metrics["em"][template] * num_tokens)
            # Loss is already normalized
            _add_to_metric("loss", self._single_batch_metrics["loss"][template])
            _add_to_metric("num_tokens", num_tokens)
            if self._val_mode == "test":
                _init_metric("rank_acc")
                _add_to_metric("rank_acc", self._single_batch_metrics["rank_acc"].get(template, 0.0) * num_tokens)
        self._accumulate_js_divergence(
            self._single_batch_metrics["per_example_probs_gen"],
            self._running_js_div_gen,
        )
        self._accumulate_js_divergence(
            self._single_batch_metrics["per_example_probs_lm"],
            self._running_js_div_lm,
        )
        self._accumulate_hidden_sim(
            self._single_batch_metrics["per_example_hidden_gen"],
            self._running_hidden_sim_gen,
            self._running_hidden_sim_margin_gen,
        )
        self._accumulate_hidden_sim(
            self._single_batch_metrics["per_example_hidden_lm"],
            self._running_hidden_sim_lm,
            self._running_hidden_sim_margin_lm,
        )

    def finalize_validation(self, global_step: int) -> bool:
        """Returns if we should early stop training."""
        # Aggregate validation metrics across all ranks
        torch.distributed.all_reduce(self._running_metrics["num_tokens"])
        metrics = calculate_total_metrics(self._running_metrics)
        squad_metrics = self._squad.compute()
        # Validation metrics
        log_dict = {
            f"{self._val_mode}/accuracy": self._acc.compute().item(),
            f"{self._val_mode}/ppl": self._ppl.compute().item(),
            # Generation metrics
            f"{self._val_mode}/exact_match": squad_metrics["exact_match"].item(),
            f"{self._val_mode}/f1": squad_metrics["f1"].item(),
            f"{self._val_mode}/bleu": self._bleu.compute().item(),
            f"{self._val_mode}/rougeL": self._rouge.compute()["rougeL_fmeasure"].item(),
        }
        for key, value in metrics.items():
            if key not in ["num_tokens"]:
                if key.startswith("grad/"):
                    log_dict[f"grad/{self._val_mode}/{key[len('grad/') :]}"] = value.item()
                else:
                    log_dict[f"{self._val_mode}/{key}"] = value.item()

        # Normalize and log template metrics
        normalized_metrics_per_template, metrics_per_dataset = normalize_per_template_metrics(
            self._running_metrics_per_template, self._val_mode
        )
        log_dict.update(normalized_metrics_per_template)
        log_dict.update(metrics_per_dataset)
        # The accuracy per template is calculated differently as we use the torchmetrics accumulators directly
        # self.acc_per_template has all templates over all datasets.
        for template, accuracy_metric in self._acc_per_template.items():
            log_dict[f"per_template/{self._val_mode}_acc_{template}"] = accuracy_metric.compute().item()

        rougeL_per_dataset = {}
        for dataset_template, rougeL_metric in self._rougeL_per_template.items():
            rougeL = rougeL_metric.compute()["rougeL_fmeasure"].item()
            dataset_name, template_name = dataset_template.split(";")
            rougeL_per_dataset.setdefault(dataset_name, {})[template_name] = rougeL
            log_dict[f"per_template/{self._val_mode}_rougeL_{dataset_template}"] = rougeL

        em_per_dataset = {}
        per_template_em_prefix = f"per_template/{self._val_mode}_em_"
        for metric_name, em in normalized_metrics_per_template.items():
            if not metric_name.startswith(per_template_em_prefix):
                continue
            dataset_name, template_name = metric_name[len(per_template_em_prefix) :].split(";")
            em_per_dataset.setdefault(dataset_name, {})[template_name] = em

        log_dict.update(self._log_per_dataset_metrics(em_per_dataset, "em"))
        log_dict.update(self._log_per_dataset_metrics(rougeL_per_dataset, "rougeL"))

        rank_acc_per_dataset = {}
        per_template_rank_acc_prefix = f"per_template/{self._val_mode}_rank_acc_"
        per_template_rank_accs = []
        for metric_name, rank_acc in normalized_metrics_per_template.items():
            if not metric_name.startswith(per_template_rank_acc_prefix):
                continue
            per_template_rank_accs.append(rank_acc)
            dataset_name, template_name = metric_name[len(per_template_rank_acc_prefix) :].split(";")
            rank_acc_per_dataset.setdefault(dataset_name, {})[template_name] = rank_acc
        if per_template_rank_accs:
            log_dict[f"{self._val_mode}/rank_accuracy"] = sum(per_template_rank_accs) / len(per_template_rank_accs)
        if rank_acc_per_dataset:
            log_dict.update(self._log_per_dataset_metrics(rank_acc_per_dataset, "rank_acc"))

        # Synchronize the prediction data and per-example JS divergence across ranks
        all_predictions = [None for _ in range(self._world_size)]
        torch.distributed.all_gather_object(all_predictions, self._prediction_data)
        all_js_div_gen = [None for _ in range(self._world_size)]
        torch.distributed.all_gather_object(all_js_div_gen, self._running_js_div_gen)
        all_js_div_lm = [None for _ in range(self._world_size)]
        torch.distributed.all_gather_object(all_js_div_lm, self._running_js_div_lm)
        all_hidden_sim_gen = [None for _ in range(self._world_size)]
        torch.distributed.all_gather_object(all_hidden_sim_gen, self._running_hidden_sim_gen)
        all_hidden_sim_lm = [None for _ in range(self._world_size)]
        torch.distributed.all_gather_object(all_hidden_sim_lm, self._running_hidden_sim_lm)
        all_hidden_sim_margin_gen = [None for _ in range(self._world_size)]
        torch.distributed.all_gather_object(all_hidden_sim_margin_gen, self._running_hidden_sim_margin_gen)
        all_hidden_sim_margin_lm = [None for _ in range(self._world_size)]
        torch.distributed.all_gather_object(all_hidden_sim_margin_lm, self._running_hidden_sim_margin_lm)

        should_stop = torch.tensor(False, device=self._device, dtype=torch.bool)
        if self._is_rank_zero:
            merged_prediction_data = {}
            for prediction_data in all_predictions:
                for dataset_name, templates in prediction_data.items():
                    for template_name, examples in templates.items():
                        for example_id, data in examples.items():
                            merged_prediction_data.setdefault(dataset_name, {}).setdefault(template_name, {})[example_id] = data

            merged_js_div_gen = _merge_per_example_dict(all_js_div_gen)
            merged_js_div_lm = _merge_per_example_dict(all_js_div_lm)
            self._log_per_example_metric(log_dict, merged_js_div_gen, "js_div_gen")
            self._log_per_example_metric(log_dict, merged_js_div_lm, "js_div_lm")
            if merged_js_div_gen or merged_js_div_lm:
                merged_prediction_data["__js_div__"] = {"gen": merged_js_div_gen, "lm": merged_js_div_lm}

            merged_hidden_sim_gen = _merge_per_example_dict(all_hidden_sim_gen)
            merged_hidden_sim_lm = _merge_per_example_dict(all_hidden_sim_lm)
            merged_hidden_sim_margin_gen = _merge_per_example_dict(all_hidden_sim_margin_gen)
            merged_hidden_sim_margin_lm = _merge_per_example_dict(all_hidden_sim_margin_lm)
            self._log_per_example_metric(log_dict, merged_hidden_sim_gen, "hidden_sim_gen")
            self._log_per_example_metric(log_dict, merged_hidden_sim_lm, "hidden_sim_lm")
            self._log_per_example_metric(log_dict, merged_hidden_sim_margin_gen, "hidden_sim_margin_gen")
            self._log_per_example_metric(log_dict, merged_hidden_sim_margin_lm, "hidden_sim_margin_lm")
            if merged_hidden_sim_gen or merged_hidden_sim_lm:
                merged_prediction_data["__hidden_sim__"] = {"gen": merged_hidden_sim_gen, "lm": merged_hidden_sim_lm}
            if merged_hidden_sim_margin_gen or merged_hidden_sim_margin_lm:
                merged_prediction_data["__hidden_sim_margin__"] = {
                    "gen": merged_hidden_sim_margin_gen,
                    "lm": merged_hidden_sim_margin_lm,
                }

            self._metric_logger.log_dict(
                log_dict,
                step=global_step,
            )
            self._user_logger.info(log_dict)
            self._checkpointer.save_checkpoint_metrics(log_dict, merged_prediction_data, self._val_mode, self._test_on_val_data)
            better_than_best = self._checkpointer.delete_old_checkpoints_and_check_early_stop(log_dict)
            if not better_than_best:
                self._running_patience -= 1
                if self._running_patience <= 0:
                    self._user_logger.info(
                        f"No improvement in {self._val_mode} for {self._patience} validations. Stopping training."
                    )
                    should_stop = torch.tensor(True, device=self._device, dtype=torch.bool)
                else:
                    self._user_logger.info(
                        f"No improvement in {self._val_mode}. Still have {self._running_patience} validations left."
                    )
            else:
                self._running_patience = self._patience
                self._user_logger.info(f"New best checkpoint for {self._val_mode}! Resetting patience counter.")

        # Broadcast the stop decision to all ranks to ensure synchronization
        if self._world_size > 1:
            torch.distributed.broadcast(should_stop, src=0)

        self._should_calculate_val_metrics = False
        self._running_metrics = defaultdict(lambda: torch.tensor(0.0, device=self._device))
        self._running_metrics_per_template = {}

        return bool(should_stop.item())

    def _log_per_dataset_metrics(self, metric_per_dataset: dict[str, dict[str, float]], metric_name: str) -> dict[str, float]:
        """Main metrics:
        - Average metric over all templates in one dataset: This doesn't need to be the same as metric computed
              from the overall acc metric as that one is token weighted and this one is template weighted
        - Standard deviation of that metric
        - Max metric difference between templates in the same dataset to get a sense of worst case performance
              drop across templates in the same dataset
        - Worst template performance to get a sense of how bad it can be on some templates in the same dataset
        """
        log_dict = {}
        dataset_metrics = []
        dataset_metric_stds = []
        max_metric_diffs = []
        worst_metric_per_template = []
        best_metric_per_template = []
        for dataset_name, metrics in metric_per_dataset.items():
            dataset_metric = sum(metrics.values()) / len(metrics)
            dataset_metric_variance = sum((metric - dataset_metric) ** 2 for metric in metrics.values()) / len(metrics)
            dataset_metric_std = dataset_metric_variance**0.5
            min_performance = min(metrics.values())
            max_performance = max(metrics.values())
            max_metric_diff = max_performance - min_performance
            log_dict[f"per_dataset/{self._val_mode}_{metric_name}_mean_{dataset_name}"] = dataset_metric
            log_dict[f"per_dataset/{self._val_mode}_{metric_name}_std_{dataset_name}"] = dataset_metric_std
            log_dict[f"per_dataset/{self._val_mode}_{metric_name}_max_diff_{dataset_name}"] = max_metric_diff
            log_dict[f"per_dataset/{self._val_mode}_{metric_name}_worst_template_{dataset_name}"] = min_performance
            log_dict[f"per_dataset/{self._val_mode}_{metric_name}_best_template_{dataset_name}"] = max_performance
            dataset_metrics.append(dataset_metric)
            dataset_metric_stds.append(dataset_metric_std)
            max_metric_diffs.append(max_metric_diff)
            worst_metric_per_template.append(min_performance)
            best_metric_per_template.append(max_performance)

        log_dict[f"{self._val_mode}/{metric_name}_mean_across_datasets"] = sum(dataset_metrics) / len(dataset_metrics)
        log_dict[f"{self._val_mode}/{metric_name}_std_mean_across_datasets"] = sum(dataset_metric_stds) / len(
            dataset_metric_stds
        )
        log_dict[f"{self._val_mode}/{metric_name}_max_diff_mean_across_datasets"] = sum(max_metric_diffs) / len(
            max_metric_diffs
        )
        log_dict[f"{self._val_mode}/{metric_name}_worst_template_mean_across_datasets"] = sum(worst_metric_per_template) / len(
            worst_metric_per_template
        )
        log_dict[f"{self._val_mode}/{metric_name}_best_template_mean_across_datasets"] = sum(best_metric_per_template) / len(
            best_metric_per_template
        )
        return log_dict

    # GRADIENT METRICS

    def log_gradient_aggregation_metrics(self, agg_metrics: dict[str, torch.Tensor]) -> None:
        # We normalize the gradient metrics by the number of evaluations so we add a counter
        self._gradient_metrics["grad_metrics_count"] = 1.0
        self._gradient_metrics.update(agg_metrics)

    def log_gradient_metrics(
        self,
        grads_per_template: torch.Tensor,
        module_split: dict[str, list[tuple[int, int]]] | None = None,
        rank_shard: tuple[int, int] | None = None,
    ) -> None:
        with torch.no_grad():
            self._gradient_metrics = {}
            T = grads_per_template.shape[0]

            # Partial squared norms and mean-gradient squared norm over this rank's parameter shard.
            # all_reduce(sum) across ranks makes them exact for the full parameter vector.
            sq_norms = (grads_per_template**2).sum(dim=1)  # [T]
            mean_grad_sq_norm = (grads_per_template.mean(dim=0) ** 2).sum()  # scalar
            if self._world_size > 1:
                torch.distributed.all_reduce(sq_norms)
                torch.distributed.all_reduce(mean_grad_sq_norm)

            grad_norms = sq_norms.sqrt()
            self._gradient_metrics["grad/norms_mean"] = grad_norms.mean().item()
            self._gradient_metrics["grad/norms_std"] = grad_norms.std().item() if T > 1 else 0.0

            # Variance and zero-pct are element-wise over parameters — correct per shard.
            # calculate_total_metrics averages across ranks, giving a valid global estimate.
            self._gradient_metrics["grad/variance"] = grads_per_template.var(dim=0).mean().item() if T > 1 else 0.0
            self._gradient_metrics["grad/zero_gradient_pct"] = (
                1.0 - (grads_per_template != 0).to(grads_per_template.dtype).sum() / grads_per_template.numel()
            )

            # Cancellation: how much does averaging reduce gradient magnitude relative to per-template norms
            # 0 = no cancellation (all templates agree), 1 = perfect cancellation
            self._gradient_metrics["grad/cancellation"] = (
                1.0 - mean_grad_sq_norm.sqrt() / grad_norms.mean().clamp_min(1e-8)
            ).item()
            del mean_grad_sq_norm

            if T > 1:
                # Raw Gram matrix: partial dot products over this rank's shard [T x T].
                # all_reduce(sum) gives exact full dot products, consistent with the all_reduced sq_norms.
                raw_gram = grads_per_template @ grads_per_template.T
                if self._world_size > 1:
                    torch.distributed.all_reduce(raw_gram)

                norm_outer = (grad_norms.unsqueeze(1) * grad_norms.unsqueeze(0)).clamp_min(1e-8)
                gram = raw_gram / norm_outer  # exact pairwise cosine similarities [T x T]
                del raw_gram, norm_outer

                # Pairwise cosine similarities (upper triangle, excluding diagonal)
                idx = torch.triu_indices(T, T, offset=1)
                pairwise = gram[idx[0], idx[1]]
                self._gradient_metrics["grad/pairwise_cos_sim_mean"] = pairwise.mean().item()
                self._gradient_metrics["grad/pairwise_cos_sim_min"] = pairwise.min().item()
                self._gradient_metrics["grad/pairwise_cos_sim_std"] = pairwise.std().item()
                del pairwise

                # Effective rank via entropy of normalized eigenvalue spectrum
                # eigh requires float32 — cast up, compute, result is a scalar so dtype doesn't matter
                eigvals = torch.linalg.eigh(gram.float()).eigenvalues.clamp_min(0.0)
                eigvals = eigvals / eigvals.sum().clamp_min(1e-8)
                entropy = -(eigvals * eigvals.clamp_min(1e-8).log()).sum()
                self._gradient_metrics["grad/effective_rank"] = entropy.exp().item()
                del eigvals, entropy, gram

                # Sign conflict: element-wise, correct per shard (averaged across ranks by calculate_total_metrics)
                signs = grads_per_template.sign()
                has_pos = (signs > 0).any(dim=0)
                has_neg = (signs < 0).any(dim=0)
                self._gradient_metrics["grad/sign_conflict_pct"] = (has_pos & has_neg).float().mean().item()
                del signs, has_pos, has_neg

            del grad_norms, sq_norms

            if module_split is not None and rank_shard is not None:
                self._log_per_module_gradient_metrics(grads_per_template, module_split, rank_shard, T)

            # We normalize the gradient metrics by the number of evaluations so we add a counter
            self._gradient_metrics["grad_metrics_count"] = 1.0

    def _log_per_module_gradient_metrics(
        self,
        grads_per_template: torch.Tensor,
        module_split: dict[str, list[tuple[int, int]]],
        rank_shard: tuple[int, int],
        T: int,
    ) -> None:
        """Compute pairwise cosine similarity, sign conflict, and norm per model module (attn/mlp/other per layer).

        For each module, partial dot products and squared norms from this rank's shard are all_reduced
        to get exact global values before computing the final scalars.
        """
        R_start, R_end = rank_shard
        device = grads_per_template.device
        dtype = grads_per_template.dtype
        triu_idx = torch.triu_indices(T, T, offset=1, device=device) if T > 1 else None

        per_type: dict[str, dict[str, list[float]]] = {}

        for module_key, intervals in module_split.items():
            partial_sq_norms = torch.zeros(T, device=device, dtype=dtype)
            partial_raw_gram = torch.zeros(T, T, device=device, dtype=dtype)
            conflicted_count = torch.zeros(1, device=device, dtype=torch.float32)
            module_size = sum(end - start for start, end in intervals)

            for m_start, m_end in intervals:
                local_start = max(m_start, R_start) - R_start
                local_end = min(m_end, R_end) - R_start
                if local_start >= local_end:
                    continue
                g = grads_per_template[:, local_start:local_end]
                partial_sq_norms += (g**2).sum(dim=1)
                partial_raw_gram += g @ g.T
                signs = g.sign()
                conflicted_count += (signs.gt(0).any(0) & signs.lt(0).any(0)).float().sum()

            if self._world_size > 1:
                torch.distributed.all_reduce(partial_sq_norms)
                torch.distributed.all_reduce(partial_raw_gram)
                torch.distributed.all_reduce(conflicted_count)

            norms = partial_sq_norms.sqrt()
            norms_mean = norms.mean().item()
            sign_conflict = (conflicted_count / max(module_size, 1)).item()

            parts = module_key.split("/")
            type_name = parts[1] if len(parts) > 1 else "other"
            layer_name = parts[0]  # e.g. "layer_00" or "other"

            self._gradient_metrics[f"grad/norms_mean/{type_name}/{layer_name}"] = norms_mean
            self._gradient_metrics[f"grad/sign_conflict_pct/{type_name}/{layer_name}"] = sign_conflict

            if T > 1:
                norm_outer = (norms.unsqueeze(1) * norms.unsqueeze(0)).clamp_min(1e-8)
                cos_sim_matrix = partial_raw_gram / norm_outer
                pairwise_cos_sim = cos_sim_matrix[triu_idx[0], triu_idx[1]].mean().item()
                self._gradient_metrics[f"grad/pairwise_cos_sim_mean/{type_name}/{layer_name}"] = pairwise_cos_sim
            else:
                pairwise_cos_sim = float("nan")

            per_type.setdefault(type_name, {"pairwise_cos_sim": [], "sign_conflict": [], "norms": []})
            per_type[type_name]["pairwise_cos_sim"].append(pairwise_cos_sim)
            per_type[type_name]["sign_conflict"].append(sign_conflict)
            per_type[type_name]["norms"].append(norms_mean)

        for type_name, type_metrics in per_type.items():
            valid_cos_sims = [v for v in type_metrics["pairwise_cos_sim"] if not (v != v)]  # filter nan
            if valid_cos_sims:
                self._gradient_metrics[f"grad/pairwise_cos_sim_mean/{type_name}"] = sum(valid_cos_sims) / len(valid_cos_sims)
            self._gradient_metrics[f"grad/sign_conflict_pct/{type_name}"] = sum(type_metrics["sign_conflict"]) / len(
                type_metrics["sign_conflict"]
            )
            self._gradient_metrics[f"grad/norms_mean/{type_name}"] = sum(type_metrics["norms"]) / len(type_metrics["norms"])

    # HELPERS
    def _initialize_acc(self):
        return Accuracy(
            task="multiclass",
            num_classes=self._num_classes,
            ignore_index=-100,
            dist_sync_on_step=True,
        ).to(self._device)

    def _initialize_single_batch_metrics(self):
        self._single_batch_metrics: dict[str, dict[str, torch.Tensor | list[torch.Tensor]]] = {
            "em": {},
            "rank_acc": {},
            "loss": {},
            "num_tokens": {},
            "per_example_probs_gen": {},
            "per_example_probs_lm": {},
            "per_example_hidden_lm": {},
            "per_example_hidden_gen": {},
            "example_ids": {},
        }

    def get_num_tokens(self) -> torch.Tensor:
        torch.distributed.all_reduce(self._running_metrics["num_tokens"])
        return self._running_metrics["num_tokens"]

    @staticmethod
    def _pairwise_js_divergence_per_example(probs_list: list[torch.Tensor]) -> torch.Tensor:
        """Mean pairwise JS divergence across all template pairs, per example.

        Input: list of [B, V] CPU tensors. Output: [B] CPU tensor.
        """
        n = len(probs_list)
        B = probs_list[0].size(0)
        js_sum = torch.zeros(B, dtype=probs_list[0].dtype)
        n_pairs = 0
        eps = torch.finfo(probs_list[0].dtype).tiny
        for i in range(n):
            for j in range(i + 1, n):
                p = probs_list[i].clamp_min(eps)
                q = probs_list[j].clamp_min(eps)
                m = (0.5 * (p + q)).clamp_min(eps)
                js = 0.5 * ((p * (p.log() - m.log())).sum(dim=1) + (q * (q.log() - m.log())).sum(dim=1))
                js_sum += js
                n_pairs += 1
        return js_sum / n_pairs if n_pairs > 0 else js_sum

    def _accumulate_js_divergence(
        self,
        per_example_probs: dict[str, torch.Tensor],
        running_div: dict[str, dict[str, float]],
    ) -> None:
        probs_items = list(per_example_probs.items())
        if len(probs_items) < 2:
            return
        dataset_template = probs_items[0][0]
        dataset_name = dataset_template.split(";")[0]
        example_ids = self._single_batch_metrics["example_ids"][dataset_template]
        js_per_example = self._pairwise_js_divergence_per_example([p for _, p in probs_items])
        ds_div = running_div.setdefault(dataset_name, {})
        for b, example_id in enumerate(example_ids):
            ds_div[example_id] = js_per_example[b].item()

    def _accumulate_hidden_sim(
        self,
        per_example_hidden: dict[str, torch.Tensor],
        running_sim: dict[str, dict[str, float]],
        running_margin: dict[str, dict[str, float]],
    ) -> None:
        hidden_items = list(per_example_hidden.items())
        if len(hidden_items) < 2:
            return
        dataset_template = hidden_items[0][0]
        dataset_name = dataset_template.split(";")[0]
        example_ids = self._single_batch_metrics["example_ids"][dataset_template]
        hidden_states_list = [h for _, h in hidden_items]
        sim_per_example = pairwise_cosine_sim_per_example(hidden_states_list)
        margin_per_example = pairwise_cosine_margin_per_example(hidden_states_list)
        ds_sim = running_sim.setdefault(dataset_name, {})
        ds_margin = running_margin.setdefault(dataset_name, {})
        for b, example_id in enumerate(example_ids):
            ds_sim[example_id] = sim_per_example[b].item()
            ds_margin[example_id] = margin_per_example[b].item()

    def _log_per_example_metric(
        self,
        log_dict: dict,
        per_example_metric: dict[str, dict[str, float]],
        metric_name: str,
    ) -> None:
        per_dataset = {
            dataset_name: sum(scores.values()) / len(scores) for dataset_name, scores in per_example_metric.items() if scores
        }
        for dataset_name, mean_value in per_dataset.items():
            log_dict[f"per_dataset/{self._val_mode}_{metric_name}_{dataset_name}"] = mean_value
        if per_dataset:
            log_dict[f"{self._val_mode}/{metric_name}_mean_across_datasets"] = sum(per_dataset.values()) / len(per_dataset)


def _merge_per_example_dict(all_values: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Merge per-rank per-example dicts into a single dict[dataset_name][example_id] -> value."""
    merged: dict[str, dict[str, float]] = {}
    for values in all_values:
        for dataset_name, example_scores in values.items():
            merged.setdefault(dataset_name, {}).update(example_scores)
    return merged


def calculate_single_template_batches_losses(
    loss_per_template: dict[str, torch.Tensor],
    num_tokens_per_template: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    losses = torch.stack(list(loss_per_template.values()))
    num_tokens = sum(num_tokens_per_template.values())
    return {
        "distance_loss": torch.abs(torch.max(losses) - torch.min(losses)),
        "variance_loss": torch.var(losses, unbiased=False),
        "max_loss": torch.max(losses),
        "sum_loss": losses.sum(),
        "loss": losses.mean(),
        "num_tokens": num_tokens,
    }


def calculate_total_metrics(
    running_metrics: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Reduce running metrics to rank 0.

    Loss-like metrics are normalized by total number of tokens.
    Gradient geometry metrics (keys prefixed with "grad/") are normalized by
    the number of gradient metric evaluations.

    Args:
        running_metrics: dict[str, torch.Tensor]: Running metrics collected during training or evaluation.

    Returns:
        total_metrics: dict[str, torch.Tensor]: Aggregated and normalized metrics.
    """

    total_metrics = {}

    if "grad_metrics_count" in running_metrics:
        grad_metrics_count = running_metrics.pop("grad_metrics_count")
        torch.distributed.all_reduce(grad_metrics_count)
        total_metrics["grad_metrics_count"] = grad_metrics_count
    for key, value in running_metrics.items():
        if key == "num_tokens":
            # No need to normalize the token count and we already reduced it
            total_metrics[key] = value
            continue

        torch.distributed.all_reduce(value)
        if key.startswith("grad/"):
            total_metrics[key] = value / grad_metrics_count if grad_metrics_count > 0 else float("inf")
        else:
            total_metrics[key] = value / running_metrics["num_tokens"] if running_metrics["num_tokens"] > 0 else float("inf")
    return total_metrics


def normalize_per_template_metrics(
    running_single_batch_metrics: dict[str, dict[str, torch.Tensor]], val_mode: str
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Reduce the per template metrics to rank 0. Then normalize by total number of tokens.

    Also calculate the average normalized metric per dataset.

    Args:
        running_single_batch_metrics: dict[str, dict[str, torch.Tensor]]: Running metrics per template.
        val_mode: str: The validation mode (e.g. "val", "test") to use in the metric names.
    Returns:
        normalized_single_batch_metrics: dict[str, torch.Tensor]: Normalized metrics per template.
        metrics_per_dataset: dict[str, torch.Tensor]: Average normalized metrics per dataset.
    """
    normalized_single_batch_metrics = {}
    metrics_per_dataset = {}

    def _reduce_and_normalize_metric(metric_key: str):
        metric_value: torch.Tensor = running_single_batch_metrics[metric_key][template]
        torch.distributed.reduce(metric_value, dst=0)
        normalized_metric = (metric_value / num_tokens).item() if num_tokens > 0 else float("inf")
        normalized_single_batch_metrics[f"per_template/{val_mode}_{metric_key}_{template}"] = normalized_metric
        dataset_name = template.split(";")[0]
        metrics_per_dataset.setdefault(f"per_dataset/{val_mode}_{metric_key}_{dataset_name}", []).append(normalized_metric)

    for template, num_tokens in running_single_batch_metrics["num_tokens"].items():
        torch.distributed.reduce(num_tokens, dst=0)
        _reduce_and_normalize_metric("em")
        if "rank_acc" in running_single_batch_metrics:
            _reduce_and_normalize_metric("rank_acc")
        _reduce_and_normalize_metric("loss")
    for dataset_metric_key, dataset_metrics in metrics_per_dataset.items():
        metrics_per_dataset[dataset_metric_key] = sum(dataset_metrics) / len(dataset_metrics)
    return normalized_single_batch_metrics, metrics_per_dataset
