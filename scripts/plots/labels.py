"""Canonical figure/table labels — single source of truth for model/metric/method names."""

from __future__ import annotations

MODEL_LABELS: dict[str, str] = {
    "Qwen-1B": "Qwen3-0.6B",
    "Qwen-8B": "Qwen3-8B",
    "Llama-1B": "Llama3.2-1B",
    "Llama-8B": "Llama3.1-8B",
}


METHOD_LABELS: dict[str, str] = {
    "single_0": "Single first template",
    "single_1": "Single second template",
    "single_2": "Single third template",
    "all_shuffled": "All shuffled",
    "all_in_one_batch": "All-in-One-Batch",
    "one_at_a_time": "One-at-a-Time",
    "ppcl": "PPCL",
    "coin": "CoIN",
    "coin_gen": r"CoIN$_\mathrm{prompt}$",
    "ties": "Prompt-TIES",  # OUR gradient-merging method
    "dare_ties": "Prompt-DARE",  # OUR gradient-merging method
    # template-count / template-choice experiment variants
    "single_random": "Single random template",
    "single_best": "Single best template",
    "single_worst": "Single worst template",
    "all_shuffled_2_templates": "Single first two templates",
    "all_shuffled_3_templates": "Single first three templates",
    "all_shuffled_non_majority": "All shuffled, all templates",
}

METHOD_SHORT: dict[str, str] = {
    "single_0": "S0",
    "single_1": "S1",
    "single_2": "S2",
    "all_shuffled": "shuf",
    "all_in_one_batch": "1-batch",
    "one_at_a_time": "1@time",
    "ppcl": "PPCL",
    "coin": "CoIN",
    "coin_gen": "CoIN-p",
    "ties": "P-TIES",
    "dare_ties": "P-DARE",
}

# --- Metrics ---------------------------------------------------------------
METRIC_LABELS: dict[str, str] = {
    "em": "EM",
    "rougeL": "ROUGE-L",
    "rank_acc": "Rank classification accuracy",
}

CLV_LABEL: str = "Conditional local variance"

VIEW_LABELS: dict[str, str] = {"gen": "prompt", "lm": "label"}


JS_PROMPT = r"$\mathrm{JS}^{\mathrm{prompt}}$"
JS_LABEL = r"$\mathrm{JS}^{\mathrm{label}}$"
DIFF_PROMPT = r"$\mathrm{Diff}^{\mathrm{prompt}}$"
DIFF_LABEL = r"$\mathrm{Diff}^{\mathrm{label}}$"
JS_BY_VIEW: dict[str, str] = {"gen": JS_PROMPT, "lm": JS_LABEL}
DIFF_BY_VIEW: dict[str, str] = {"gen": DIFF_PROMPT, "lm": DIFF_LABEL}


COIN_RO_LABEL = r"$\mathrm{CoIN}_\mathrm{label}$"
COIN_RO_PROMPT = r"$\mathrm{CoIN}_\mathrm{prompt}$"

MODEL_MACROS: dict[str, str] = {
    "Qwen-1B": r"\QwenI{}",
    "Qwen-8B": r"\QwenB{}",
    "Llama-1B": r"\LlamaI{}",
    "Llama-8B": r"\LlamaB{}",
}

METHOD_MACROS: dict[str, str] = {
    "single_0": r"\textsc{Single} first template",
    "single_1": r"\textsc{Single} second template",
    "single_2": r"\textsc{Single} third template",
    "all_shuffled": r"\textsc{All shuffled}",
    "all_in_one_batch": r"\textsc{All-in-One-Batch}",
    "one_at_a_time": r"\textsc{One-at-a-Time}",
    "ppcl": r"\textsc{PPCL}",
    "coin": r"\textsc{CoIN}",
    "coin_gen": r"$\text{CoIN}_\text{prompt}$",
    "ties": r"\textsc{Prompt-TIES}",  # OUR method (cite-free)
    "dare_ties": r"\textsc{Prompt-DARE}",  # OUR method
}

X_METRIC_MACROS: dict[str, str] = {
    "margin": r"$\mathrm{Diff}$",
    "js_div": r"$\mathrm{JS}$",
}
