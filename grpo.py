"""TRL GRPO training with different prompt-template data constructions.

Three data constructions, selected via cfg.batch_mode:
  - single_<n>:       only template <n> of each example; standard GRPO groups (G rollouts of one prompt)
  - one_at_a_time:    one row per (example, template); all templates mix naturally across training
  - all_in_one_batch: one advantage group covers all templates of one example,
                      i.e. num_templates * (num_generations / num_templates) rollouts

Data comes from src/data/prepare_grpo_data.py (plain prompt/answer strings, tokenizer-independent).
During training only the boxed exact-match reward is monitored; per-template evaluation runs
offline via the existing generation pipeline on the saved HF checkpoints.

Run in the trl env:
    python grpo.py model_name=Qwen-1.7B run_name=my-run batch_mode=one_at_a_time
"""

import os
from collections import defaultdict

import numpy as np
import torch
from datasets import Dataset, load_from_disk
from omegaconf import DictConfig, OmegaConf
from print_on_steroids import logger
from torch.utils.data import Sampler
from transformers import AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

from src.data.utils import get_grpo_dataset_path
from src.utils import wait_for_debugger

# Maps canonical model name → HuggingFace Hub model ID, for base and instruct variants.
MODEL_HF_ID_MAP: dict[str, dict[str, str]] = {
    "Llama-1B": {"base": "meta-llama/Llama-3.2-1B", "instruct": "meta-llama/Llama-3.2-1B-Instruct"},
    "Llama-8B": {"base": "meta-llama/Llama-3.1-8B", "instruct": "meta-llama/Llama-3.1-8B-Instruct"},
    "Qwen-1B": {"base": "Qwen/Qwen3-0.6B-Base", "instruct": "Qwen/Qwen3-0.6B"},
    "Qwen-1.7B": {"base": "Qwen/Qwen3-1.7B-Base", "instruct": "Qwen/Qwen3-1.7B"},
    "Qwen-8B": {"base": "Qwen/Qwen3-8B-Base", "instruct": "Qwen/Qwen3-8B"},
}

SYSTEM_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------


# Taken from https://github.com/QwenLM/Qwen2.5-Math/blob/a45202bd16f1ec06f433442dc1152d0074773465/evaluation/parser.py#L412
def find_box(pred_str: str):
    ans = pred_str.split("boxed")[-1]
    if not ans:
        return ""
    if ans[0] == "{":
        stack = 1
        a = ""
        for c in ans[1:]:
            if c == "{":
                stack += 1
                a += c
            elif c == "}":
                stack -= 1
                if stack == 0:
                    break
                a += c
            else:
                a += c
        return a
    return ""


def boxed_exact_match_reward(completions, gold_answer, template_idx, log_metric, **_kwargs) -> list[float]:
    """1.0 if the last \\boxed{} answer matches gold (case-insensitive), else 0.0.

    Also logs the mean reward per template position so template-robustness can be monitored
    during training (the real per-template evaluation happens offline).
    """
    rewards = []
    for completion, gold in zip(completions, gold_answer):
        # With conversational prompts TRL passes completions as [{"role": "assistant", "content": ...}]
        text = completion[-1]["content"] if isinstance(completion, list) else completion
        extracted = find_box(text).strip().lower()
        rewards.append(1.0 if extracted and extracted == gold.strip().lower() else 0.0)
    for idx in sorted(set(template_idx)):
        template_rewards = [reward for reward, t_idx in zip(rewards, template_idx) if t_idx == idx]
        log_metric(f"em_template_{idx}", sum(template_rewards) / len(template_rewards))
    return rewards


def boxed_format_reward(completions, **_kwargs) -> list[float]:
    """1.0 if the completion contains any parseable \\boxed{} answer, regardless of correctness.

    Cold-start shaping for base models that rarely produce the format: within a group, boxed
    completions outrank unboxed ones even while exact-match is still all-zero. Must be weighted
    below the exact-match reward (grpo.format_reward_weight) so correctness always dominates.
    """
    rewards = []
    for completion in completions:
        text = completion[-1]["content"] if isinstance(completion, list) else completion
        rewards.append(1.0 if "\\boxed{" in text else 0.0)
    return rewards


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_grpo_dataset(cfg: DictConfig, split: str) -> Dataset:
    data_location = cfg.get("data_dir") or os.path.join(cfg.project_dir, "data")
    path = get_grpo_dataset_path(
        data_location=data_location,
        dataset_name=cfg.dataset_name,
        split=split,
        limit=cfg.limit_samples_per_dataset_split[0 if split == "train" else 1],
        num_templates=cfg.grpo.num_templates,
    )
    try:
        dataset = load_from_disk(path)
    except OSError as exc:
        raise OSError(f"Could not load GRPO {split} dataset from {path}. Run src/data/prepare_grpo_data.py first.") from exc
    logger.info(f"Loaded GRPO {split} dataset ({len(dataset)} rows) from {path}")
    return dataset


def _select_template(dataset: Dataset, template_idx: int) -> Dataset:
    return dataset.filter(lambda idx: idx == template_idx, input_columns="template_idx", desc="Selecting template")


def _subsample_examples(dataset: Dataset, examples_per_dataset: int) -> Dataset:
    """Keep the first n examples (with all their templates) per dataset, for cheap reward eval.

    The raw datasets were shuffled at download time, so this is a random but *fixed* subset —
    deliberately fixed, so reward-eval curves are comparable across steps and runs.
    """
    if not examples_per_dataset:
        return dataset
    selected_examples = defaultdict(set)
    keep = []
    for i, (dataset_id, example_id) in enumerate(zip(dataset["dataset"], dataset["example_id"])):
        examples = selected_examples[dataset_id]
        if example_id in examples or len(examples) < examples_per_dataset:
            examples.add(example_id)
            keep.append(i)
    return dataset.select(keep)


def _assert_example_major(dataset: Dataset, num_templates: int) -> None:
    """all_in_one_batch relies on the templates of one example being consecutive rows."""
    assert (
        len(dataset) % num_templates == 0
    ), f"GRPO dataset length ({len(dataset)}) is not divisible by num_templates ({num_templates})."
    template_idx = np.array(dataset["template_idx"]).reshape(-1, num_templates)
    example_id = np.array(dataset["example_id"]).reshape(-1, num_templates)
    assert (template_idx == np.arange(num_templates)).all() and (
        example_id == example_id[:, :1]
    ).all(), "GRPO dataset is not example-major (templates of one example must be consecutive rows). Re-run prepare."


def _build_prompts(dataset: Dataset, box_prompt_location: str) -> Dataset:
    """Append the boxed-answer instruction and build the final prompt."""

    def to_prompt(prompt: str) -> dict:
        if box_prompt_location == "system":
            return {
                "prompt": [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ]
            }

        if box_prompt_location == "append":
            content = f"{prompt}\n\n{SYSTEM_INSTRUCTION}"
        elif box_prompt_location == "prepend":
            content = f"{SYSTEM_INSTRUCTION}\n\n{prompt}"
        else:
            raise ValueError(f"Invalid box_prompt_location: {box_prompt_location}. Expected 'append', 'prepend', or 'system'.")
        return {"prompt": [{"role": "user", "content": content}]}

    return dataset.map(to_prompt, input_columns="prompt", desc="Building prompts")


# ---------------------------------------------------------------------------
# Grouped sampler + trainer (all_in_one_batch mode)
# ---------------------------------------------------------------------------


class GroupedRepeatSampler(Sampler):
    """trl.trainer.utils.RepeatSampler equivalent operating on groups of `group_size` consecutive rows.

    The all_in_one_batch dataset stores the templates of one example as `group_size` consecutive
    rows. Each sampled group expands to its rows in order, each repeated `mini_repeat_count`
    times, so the group_size * mini_repeat_count completions of one example are consecutive and
    form a single GRPO advantage group.
    """

    def __init__(
        self,
        data_source,
        group_size: int,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        shuffle: bool = True,
        seed: int | None = None,
    ):
        self.group_size = group_size
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size  # number of unique groups per generation batch
        self.repeat_count = repeat_count
        self.num_groups = len(data_source) // group_size
        self.shuffle = shuffle
        if shuffle:
            self.generator = torch.Generator()
            if seed is not None:
                self.generator.manual_seed(seed)

    def __iter__(self):
        if self.shuffle:
            group_order = torch.randperm(self.num_groups, generator=self.generator).tolist()
        else:
            group_order = list(range(self.num_groups))

        chunks = [group_order[i : i + self.batch_size] for i in range(0, len(group_order), self.batch_size)]
        chunks = [chunk for chunk in chunks if len(chunk) == self.batch_size]
        for chunk in chunks:
            for _ in range(self.repeat_count):
                for group in chunk:
                    for row in range(group * self.group_size, (group + 1) * self.group_size):
                        for _ in range(self.mini_repeat_count):
                            yield row

    def __len__(self) -> int:
        return (
            (self.num_groups // self.batch_size)
            * self.batch_size
            * self.group_size
            * self.mini_repeat_count
            * self.repeat_count
        )


class GroupedGRPOTrainer(GRPOTrainer):
    """GRPO where one advantage group covers all templates of one example.

    Stock GRPO forms a group from num_generations rollouts of one prompt; here the group is
    group_size templates x (num_generations / group_size) rollouts of the same example, so the
    advantage baseline is shared across prompt formulations.
    """

    def __init__(self, *args, group_size: int, **kwargs):
        self._group_size = group_size
        super().__init__(*args, **kwargs)
        if self.num_generations % group_size != 0:
            raise ValueError(f"num_generations ({self.num_generations}) must be divisible by group_size ({group_size}).")

    def _get_train_sampler(self, dataset: Dataset | None = None) -> Sampler:
        if dataset is None:
            dataset = self.train_dataset
        return GroupedRepeatSampler(
            data_source=dataset,
            group_size=self._group_size,
            mini_repeat_count=self.num_generations // self._group_size,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------


def train_trl(cfg: DictConfig) -> None:
    model_name = cfg.model_name
    if model_name not in MODEL_HF_ID_MAP:
        raise ValueError(f"model_name must be one of {sorted(MODEL_HF_ID_MAP)}, got '{model_name}'.")
    hf_model_id = MODEL_HF_ID_MAP[model_name]["instruct" if cfg.instruct else "base"]
    batch_mode = cfg.batch_mode
    num_templates = cfg.grpo.num_templates
    logger.info(f"GRPO training: model={hf_model_id} batch_mode={batch_mode} run={cfg.run_name}")

    # GRPO always applies a chat template, so we always need the instruct tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_HF_ID_MAP[model_name]["instruct"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = _load_grpo_dataset(cfg, "train")
    if batch_mode.startswith("single_"):
        train_dataset = _select_template(train_dataset, int(batch_mode.split("_")[-1]))
    elif batch_mode == "all_in_one_batch":
        _assert_example_major(train_dataset, num_templates)
    elif batch_mode != "one_at_a_time":
        raise ValueError(f"batch_mode must be single_<n>, one_at_a_time, or all_in_one_batch for GRPO, got '{batch_mode}'.")
    train_dataset = _build_prompts(train_dataset, cfg.box_prompt_location)

    eval_dataset = None
    if cfg.run_val_every_n_steps:
        eval_dataset = _load_grpo_dataset(cfg, "validation")
        eval_dataset = _subsample_examples(eval_dataset, cfg.grpo.eval_examples_per_dataset)
        eval_dataset = _build_prompts(eval_dataset, cfg.box_prompt_location)
        logger.info(f"Reward-eval on {len(eval_dataset)} validation rows.")

    reward_funcs = [boxed_exact_match_reward]
    reward_weights = [1.0]
    if cfg.grpo.format_reward_weight:
        reward_funcs.append(boxed_format_reward)
        reward_weights.append(cfg.grpo.format_reward_weight)

    generation_batch_size = cfg.train_micro_batch_size * cfg.gradient_accumulation_steps
    if generation_batch_size % cfg.grpo.num_generations != 0:
        raise ValueError(
            f"train_micro_batch_size * gradient_accumulation_steps ({generation_batch_size}) "
            f"must be divisible by grpo.num_generations ({cfg.grpo.num_generations})."
        )

    output_dir = os.path.join(cfg.project_dir, "artifacts", "grpo", cfg.run_name)
    training_args = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.epochs,
        bf16=True,
        torch_compile=True,
        report_to="none" if cfg.offline else "wandb",
        run_name=cfg.run_name,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=cfg.run_val_every_n_steps,
        eval_on_start=False,
        save_strategy="steps",
        save_steps=cfg.run_val_every_n_steps,
        seed=cfg.seed,
        data_seed=cfg.seed,
        num_generations=cfg.grpo.num_generations,
        num_generations_eval=cfg.grpo.num_generations_eval,
        max_completion_length=cfg.grpo.max_completion_length,
        reward_weights=reward_weights,
        per_device_train_batch_size=cfg.train_micro_batch_size,
        per_device_eval_batch_size=cfg.val_batch_size,
        use_vllm=cfg.grpo.use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=cfg.grpo.vllm_gpu_memory_utilization,
        vllm_max_model_length=cfg.grpo.vllm_max_model_length,
        log_completions=cfg.log_completions,
        num_completions_to_print=cfg.num_completions_to_print,
    )

    trainer_kwargs = dict(
        model=hf_model_id,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    if batch_mode == "all_in_one_batch":
        trainer = GroupedGRPOTrainer(group_size=num_templates, **trainer_kwargs)
    else:
        trainer = GRPOTrainer(**trainer_kwargs)

    trainer.train()


def main() -> None:
    cfg = OmegaConf.merge(
        OmegaConf.load("cfgs/base_grpo_config.yaml"),
        OmegaConf.from_cli(),
    )
    assert cfg.get("model_name") is not None, "model_name must be specified, e.g. model_name=Qwen-1.7B"
    if cfg.offline:
        cfg.run_name = "offline"
    assert cfg.get("run_name") is not None, "run_name must be specified, e.g. run_name=my-run"

    set_seed(cfg.get("seed", 42))
    os.environ.setdefault("WANDB_PROJECT", cfg.metric_logger.project)
    os.environ.setdefault("WANDB_ENTITY", cfg.metric_logger.entity)
    if cfg.debug:
        wait_for_debugger(is_rank_zero=True)
    train_trl(cfg)


if __name__ == "__main__":
    main()
