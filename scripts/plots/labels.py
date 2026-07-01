"""Canonical figure/table labels — single source of truth for model/metric/method names.

Two consumers with different needs:

* **matplotlib figures** have **no LaTeX** here (``text.usetex=False``), so they use the *rendered*
  forms of the paper's preamble macros (``\\QwenI{}`` -> "Qwen3-0.6B"), with mathtext for
  sub/superscripts. NB matplotlib mathtext has no ``\\text{}`` — use ``\\mathrm{}``.
* **``.tex`` tables** (build_correlation_table.py) are compiled by Overleaf *with* the preamble, so
  they use the **actual macros** (``\\LlamaI{}``, ``\\textsc{Prompt-TIES}``, ``$\\mathrm{JS}^{...}$``).

Keep this file, the Overleaf preamble, and the Claude memory ``figure-naming-conventions`` in sync.

Mapping reference (rendered form / macro):
  \\QwenI{} \\QwenB{} \\LlamaI{} \\LlamaB{} -> Qwen3-0.6B / Qwen3-8B / Llama3.2-1B / Llama3.1-8B
  \\clv{} -> conditional local variance
  \\textsc{Prompt-TIES}/\\textsc{Prompt-DARE} -> OUR methods (ties / dare_ties)
  JS/Diff carry a SUPERSCRIPT prompt(gen)/label(lm); CoIN read-out variants keep a SUBSCRIPT.
"""

from __future__ import annotations

# ===========================================================================
# Rendered forms — for matplotlib figures (no LaTeX in this env)
# ===========================================================================

# --- Models (\QwenI{} etc.) ------------------------------------------------
MODEL_LABELS: dict[str, str] = {
    "Qwen-1B": "Qwen3-0.6B",  # \QwenI{}
    "Qwen-8B": "Qwen3-8B",  # \QwenB{}
    "Llama-1B": "Llama3.2-1B",  # \LlamaI{}  (no hyphen before version)
    "Llama-8B": "Llama3.1-8B",  # \LlamaB{}
}

# --- Methods (\textsc{...}); OUR ties/dare_ties are Prompt-TIES/Prompt-DARE -
METHOD_LABELS: dict[str, str] = {
    "single_0": "Single first template",
    "single_1": "Single second template",
    "single_2": "Single third template",
    "all_shuffled": "All shuffled",
    "all_in_one_batch": "All-in-One-Batch",
    "one_at_a_time": "One-at-a-Time",
    "ppcl": "PPCL",
    "coin": "CoIN",
    "coin_gen": r"CoIN$_\mathrm{prompt}$",  # read-out variant keeps a subscript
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

# Compact tags for in-plot point annotations (the legend carries the long names).
# S0–S2 are kept as the marker shorthand; ties/dare use P- to stay distinct from the
# ORIGINAL TIES/DARE model-merging methods.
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

# \clv{} — used as an axis label.
CLV_LABEL: str = "Conditional local variance"

# Read-out direction: generation-time (prompt / "gen") vs teacher-forced (label / "lm").
VIEW_LABELS: dict[str, str] = {"gen": "prompt", "lm": "label"}

# Cross-template metric symbols (mathtext; SUPERSCRIPT prompt(gen)/label(lm)).
JS_PROMPT = r"$\mathrm{JS}^{\mathrm{prompt}}$"
JS_LABEL = r"$\mathrm{JS}^{\mathrm{label}}$"
DIFF_PROMPT = r"$\mathrm{Diff}^{\mathrm{prompt}}$"
DIFF_LABEL = r"$\mathrm{Diff}^{\mathrm{label}}$"
JS_BY_VIEW: dict[str, str] = {"gen": JS_PROMPT, "lm": JS_LABEL}
DIFF_BY_VIEW: dict[str, str] = {"gen": DIFF_PROMPT, "lm": DIFF_LABEL}

# CoIN read-out *variants* (method variants -> keep SUBSCRIPTS, not metrics).
COIN_RO_LABEL = r"$\mathrm{CoIN}_\mathrm{label}$"
COIN_RO_PROMPT = r"$\mathrm{CoIN}_\mathrm{prompt}$"


# ===========================================================================
# LaTeX-macro forms — for .tex table output (compiled with the paper preamble)
# ===========================================================================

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

# Cross-template metric base symbols for .tex (the prompt/label superscript is usually a
# separate "readout" column in the tables, so these are the bare symbols).
X_METRIC_MACROS: dict[str, str] = {
    "margin": r"$\mathrm{Diff}$",
    "js_div": r"$\mathrm{JS}$",
}
