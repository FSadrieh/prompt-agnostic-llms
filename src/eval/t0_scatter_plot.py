"""Reproduce the T0-paper scatter plot, grouped by task category.

- split="test"    : one subplot per dataset, dots = per-template EM (T0 eval set).
- split="val"     : one subplot per dataset, dots = per-template EM, rows = val categories.
- split="val_agg" : one subplot per task category, dots = per-dataset mean EM.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _key(hf_id: str, subset: str | None, hf_split: str) -> str:
    return f"{hf_id}_{'default' if subset is None else subset}_{hf_split}"


# ── Display labels (test + validation) ────────────────────────────────────────

DATASET_LABEL: dict[str, str] = {
    # test split
    "super_glue_rte_validation": "RTE",
    "super_glue_cb_validation": "CB",
    "anli_default_test_r1": "ANLI R1",
    "anli_default_test_r2": "ANLI R2",
    "anli_default_test_r3": "ANLI R3",
    "super_glue_wsc.fixed_validation": "WSC",
    "winogrande_winogrande_xl_test": "Winogrande",
    "super_glue_copa_validation": "COPA",
    "story_cloze_2016_test": "StoryCloze",
    "hellaswag_default_test": "HellaSwag",
    "super_glue_wic_validation": "WiC",
    # validation split — Closed-Book QA
    _key("ai2_arc", "ARC-Challenge", "validation"): "ARC-C",
    _key("ai2_arc", "ARC-Easy", "validation"): "ARC-E",
    _key("kilt_tasks", "hotpotqa", "validation"): "HotpotQA",
    _key("wiki_qa", None, "validation"): "WikiQA",
    # validation split — Extractive QA
    _key("adversarial_qa", "dbidaf", "validation"): "AdvQA-BiDAF",
    _key("adversarial_qa", "dbert", "validation"): "AdvQA-BERT",
    _key("adversarial_qa", "droberta", "validation"): "AdvQA-RoBERTa",
    _key("ropes", None, "validation"): "ROPES",
    _key("quoref", None, "validation"): "Quoref",
    _key("Zaid/coqa_expanded", None, "validation"): "CoQA",
    # validation split — Multiple-Choice QA
    _key("cos_e", "v1.11", "validation"): "CoS-E",
    _key("cosmos_qa", None, "validation"): "CosmosQA",
    _key("dream", None, "validation"): "DREAM",
    _key("openbookqa", "main", "validation"): "OpenbookQA",
    _key("qasc", None, "validation"): "QASC",
    _key("quail", None, "validation"): "QuAIL",
    _key("quarel", None, "validation"): "QuaRel",
    _key("quartz", None, "validation"): "QuaRTz",
    _key("race", "high", "validation"): "RACE-H",
    _key("race", "middle", "validation"): "RACE-M",
    _key("sciq", None, "validation"): "SciQ",
    _key("social_i_qa", None, "validation"): "SIQA",
    _key("riddle_sense", None, "validation"): "RiddleSense",
    _key("wiqa", None, "validation"): "WIQA",
    _key("piqa", None, "validation"): "PIQA",
    # validation split — Sentiment
    _key("amazon_polarity", None, "test"): "Amazon",
    _key("imdb", None, "test"): "IMDB",
    _key("rotten_tomatoes", None, "validation"): "RottenTom.",
    _key("yelp_review_full", None, "test"): "Yelp",
    # validation split — Structure-to-Text
    _key("common_gen", None, "validation"): "CommonGen",
    # validation split — Summarization
    _key("cnn_dailymail", "3.0.0", "validation"): "CNN/DM",
    _key("xsum", None, "validation"): "XSum",
    # validation split — Topic Classification
    _key("ag_news", None, "test"): "AG News",
    _key("dbpedia_14", None, "test"): "DBpedia",
    _key("trec", None, "test"): "TREC",
}

# ── Test-split categories ──────────────────────────────────────────────────────

CATEGORIES: list[tuple[str, list[str]]] = [
    (
        "Natural Language Inference",
        [
            "super_glue_rte_validation",
            "super_glue_cb_validation",
            "anli_default_test_r1",
            "anli_default_test_r2",
            "anli_default_test_r3",
        ],
    ),
    (
        "Coreference Resolution",
        [
            "super_glue_wsc.fixed_validation",
            "winogrande_winogrande_xl_test",
            "super_glue_copa_validation",
        ],
    ),
    (
        "Sentence Completion",
        [
            "story_cloze_2016_test",
            "hellaswag_default_test",
        ],
    ),
    (
        "Word Sense",
        [
            "super_glue_wic_validation",
        ],
    ),
]

# ── Validation-split categories ────────────────────────────────────────────────
# Keys follow the format used in generation outputs: {hf_id}_{subset_or_default}_{hf_split}

VAL_CATEGORIES: list[tuple[str, list[str]]] = [
    (
        "Closed-Book QA",
        [
            _key("ai2_arc", "ARC-Challenge", "validation"),
            _key("ai2_arc", "ARC-Easy", "validation"),
            _key("kilt_tasks", "hotpotqa", "validation"),
            _key("wiki_qa", None, "validation"),
        ],
    ),
    (
        "Extractive QA",
        [
            _key("adversarial_qa", "dbidaf", "validation"),
            _key("adversarial_qa", "dbert", "validation"),
            _key("adversarial_qa", "droberta", "validation"),
            _key("ropes", None, "validation"),
            _key("quoref", None, "validation"),
            _key("Zaid/coqa_expanded", None, "validation"),
        ],
    ),
    (
        "Multiple-Choice QA",
        [
            _key("cos_e", "v1.11", "validation"),
            _key("cosmos_qa", None, "validation"),
            _key("dream", None, "validation"),
            _key("openbookqa", "main", "validation"),
            _key("qasc", None, "validation"),
            _key("quail", None, "validation"),
            _key("quarel", None, "validation"),
            _key("quartz", None, "validation"),
            _key("race", "high", "validation"),
            _key("race", "middle", "validation"),
            _key("sciq", None, "validation"),
            _key("social_i_qa", None, "validation"),
            _key("riddle_sense", None, "validation"),
            _key("wiqa", None, "validation"),
            _key("piqa", None, "validation"),
        ],
    ),
    (
        "Sentiment",
        [
            _key("amazon_polarity", None, "test"),
            _key("imdb", None, "test"),
            _key("rotten_tomatoes", None, "validation"),
            _key("yelp_review_full", None, "test"),
        ],
    ),
    (
        "Structure-to-Text",
        [
            _key("common_gen", None, "validation"),
        ],
    ),
    (
        "Summarization",
        [
            _key("cnn_dailymail", "3.0.0", "validation"),
            _key("xsum", None, "validation"),
        ],
    ),
    (
        "Topic Classification",
        [
            _key("ag_news", None, "test"),
            _key("dbpedia_14", None, "test"),
            _key("trec", None, "test"),
        ],
    ),
]

_PALETTE = [
    "#4878CF",
    "#D65F5F",
    "#6ACC65",
    "#B47CC7",
    "#C4AD66",
    "#77BEDB",
    "#F0A500",
    "#8C564B",
]


# ── Shared helpers ─────────────────────────────────────────────────────────────


def _per_template_scores(df: pd.DataFrame, run_names: list[str]) -> pd.DataFrame:
    """Return mean EM per (run, dataset, template), scaled to 0-100."""
    rows = df[df["run"].isin(run_names)]
    agg = rows.groupby(["run", "dataset", "template"])["em"].mean().reset_index()
    agg["em"] = agg["em"] * 100
    return agg


def _per_dataset_mean_scores(df: pd.DataFrame, run_names: list[str]) -> pd.DataFrame:
    """Return mean EM per (run, dataset) averaged over templates, scaled to 0-100."""
    rows = df[df["run"].isin(run_names)]
    agg = rows.groupby(["run", "dataset"])["em"].mean().reset_index()
    agg["em"] = agg["em"] * 100
    return agg


def _style_ax(ax: plt.Axes) -> None:
    ax.set_ylim(0, 105)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)


def _draw_dataset(
    ax: plt.Axes,
    dataset_key: str,
    template_scores: pd.DataFrame,
    run_names: list[str],
    colours: dict[str, str],
    first_dataset: str,
) -> None:
    """Scatter per-template EM scores for a single dataset."""
    ds_data = template_scores[template_scores["dataset"] == dataset_key]
    n_runs = len(run_names)
    xs_base = np.linspace(0.2, 0.8, n_runs) if n_runs > 1 else np.array([0.5])
    jitter_scale = 0.03

    for i, run in enumerate(run_names):
        run_data = ds_data[ds_data["run"] == run]["em"].values
        if len(run_data) == 0:
            continue
        rng = np.random.default_rng(seed=i)
        jitter = rng.uniform(-jitter_scale, jitter_scale, size=len(run_data))
        ax.scatter(
            np.full(len(run_data), xs_base[i]) + jitter,
            run_data,
            color=colours[run],
            s=28,
            alpha=0.85,
            linewidths=0,
            label=run if dataset_key == first_dataset else None,
            zorder=3,
        )

    ax.set_title(DATASET_LABEL.get(dataset_key, dataset_key), fontsize=9, pad=4)
    _style_ax(ax)


def _draw_val_category_agg(
    ax: plt.Axes,
    cat_name: str,
    cat_datasets: list[str],
    per_dataset_scores: pd.DataFrame,
    run_names: list[str],
    colours: dict[str, str],
) -> None:
    """Scatter per-dataset mean EM for one task category; each dot = one dataset."""
    n_runs = len(run_names)
    xs_base = np.linspace(0.2, 0.8, n_runs) if n_runs > 1 else np.array([0.5])
    jitter_scale = 0.03
    present = set(per_dataset_scores["dataset"].unique())
    visible = [d for d in cat_datasets if d in present]

    for i, run in enumerate(run_names):
        run_data = per_dataset_scores[(per_dataset_scores["run"] == run) & (per_dataset_scores["dataset"].isin(visible))][
            "em"
        ].values
        if len(run_data) == 0:
            continue
        rng = np.random.default_rng(seed=i)
        jitter = rng.uniform(-jitter_scale, jitter_scale, size=len(run_data))
        ax.scatter(
            np.full(len(run_data), xs_base[i]) + jitter,
            run_data,
            color=colours[run],
            s=28,
            alpha=0.85,
            linewidths=0,
            zorder=3,
        )

    ax.set_title(cat_name, fontsize=9, pad=4)
    _style_ax(ax)


def _add_row_header(fig: plt.Figure, axes_in_row: list[plt.Axes], label: str) -> None:
    """Draw a bold category label centred above a row of axes after layout is finalised."""
    fig.canvas.draw()
    left = min(ax.get_position().x0 for ax in axes_in_row)
    right = max(ax.get_position().x1 for ax in axes_in_row)
    top = max(ax.get_position().y1 for ax in axes_in_row)
    fig.text(
        (left + right) / 2,
        top + 0.015,
        label,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        transform=fig.transFigure,
    )


def _add_legend(fig: plt.Figure, run_names: list[str], colours: dict[str, str]) -> None:
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colours[r], markersize=9, label=r) for r in run_names
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(run_names), 5),
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )


# ── Public entry point ─────────────────────────────────────────────────────────


def plot_t0_scatter(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    output_path: str | Path | None = None,
    metric: str = "em",
    split: str = "test",
    aggregate_datasets: bool = False,
) -> None:
    """Draw the T0-style scatter plot for all runs.

    Args:
        runs: mapping run_name -> (scores_df, summary_dict) as returned by load_runs.
        output_path: if provided, save the figure there; otherwise show interactively.
        metric: currently only "em" is supported.
        split: one of
            "test"    – per-dataset subplots, dots=per-template EM (T0 eval set).
            "val"     – per-dataset subplots, dots=per-template EM, rows=val categories.
            "val_agg" – per-category subplots, dots=per-dataset mean EM.
    """
    if split == "val":
        _plot_val_scatter_per_dataset(runs, output_path)
    elif split == "val" and aggregate_datasets:
        _plot_val_scatter_agg(runs, output_path)
    else:
        _plot_test_scatter(runs, output_path)


# ── Test-split plot ────────────────────────────────────────────────────────────


def _plot_test_scatter(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    output_path: str | Path | None,
) -> None:
    run_names = list(runs.keys())
    colours = {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(run_names)}

    merged = pd.concat([df for df, _ in runs.values()], ignore_index=True)
    template_scores = _per_template_scores(merged, run_names)

    present = set(template_scores["dataset"].unique())
    nli_datasets = [d for d in CATEGORIES[0][1] if d in present]
    other_categories = [(name, [d for d in ds if d in present]) for name, ds in CATEGORIES[1:]]
    other_categories = [(name, ds) for name, ds in other_categories if ds]
    other_datasets = [d for _, ds in other_categories for d in ds]

    if not nli_datasets and not other_datasets:
        raise ValueError("No recognised datasets found in the run data.")

    n_cols = max(len(nli_datasets), len(other_datasets), 1)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=n_cols,
        figsize=(max(3.0 * n_cols, 8), 7),
        gridspec_kw={"hspace": 0.6, "wspace": 0.4},
    )
    if axes.ndim == 1:
        axes = axes.reshape(2, -1)

    first_dataset = (nli_datasets or other_datasets)[0]

    for col, ds in enumerate(nli_datasets):
        _draw_dataset(axes[0, col], ds, template_scores, run_names, colours, first_dataset)
    for col in range(len(nli_datasets), n_cols):
        axes[0, col].set_visible(False)

    row1_groups: list[tuple[str, list[plt.Axes]]] = []
    col = 0
    for cat_name, cat_datasets in other_categories:
        group_axes: list[plt.Axes] = []
        for ds in cat_datasets:
            if col < n_cols:
                _draw_dataset(axes[1, col], ds, template_scores, run_names, colours, first_dataset)
                group_axes.append(axes[1, col])
                col += 1
        if group_axes:
            row1_groups.append((cat_name, group_axes))
    for c in range(col, n_cols):
        axes[1, c].set_visible(False)

    _add_legend(fig, run_names, colours)
    fig.canvas.draw()

    if nli_datasets:
        _add_row_header(fig, [axes[0, c] for c in range(len(nli_datasets))], "Natural Language Inference")

    for cat_name, group_axes in row1_groups:
        _add_row_header(fig, group_axes, cat_name)

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved T0 scatter plot to {output_path}")
    else:
        plt.show()

    plt.close(fig)


# ── Validation per-dataset plot ────────────────────────────────────────────────


def _plot_val_scatter_per_dataset(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    output_path: str | Path | None,
) -> None:
    """One subplot per dataset, one row per task category, dots = per-template EM."""
    run_names = list(runs.keys())
    colours = {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(run_names)}

    merged = pd.concat([df for df, _ in runs.values()], ignore_index=True)
    template_scores = _per_template_scores(merged, run_names)

    present = set(template_scores["dataset"].unique())
    categories = [(name, [d for d in ds if d in present]) for name, ds in VAL_CATEGORIES]
    categories = [(name, ds) for name, ds in categories if ds]

    if not categories:
        raise ValueError("No recognised validation datasets found in the run data.")

    n_rows = len(categories)
    n_cols = max(len(ds) for _, ds in categories)
    first_dataset = categories[0][1][0]

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(max(2.2 * n_cols, 8), 2.8 * n_rows),
        gridspec_kw={"hspace": 0.9, "wspace": 0.4},
    )
    axes = np.atleast_2d(axes).reshape(n_rows, n_cols)

    row_visible_axes: list[tuple[str, list[plt.Axes]]] = []
    for row, (cat_name, cat_datasets) in enumerate(categories):
        group: list[plt.Axes] = []
        for col, ds in enumerate(cat_datasets):
            _draw_dataset(axes[row, col], ds, template_scores, run_names, colours, first_dataset)
            group.append(axes[row, col])
        for col in range(len(cat_datasets), n_cols):
            axes[row, col].set_visible(False)
        row_visible_axes.append((cat_name, group))

    _add_legend(fig, run_names, colours)
    fig.canvas.draw()

    for cat_name, group in row_visible_axes:
        _add_row_header(fig, group, cat_name)

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved validation scatter plot to {output_path}")
    else:
        plt.show()

    plt.close(fig)


# ── Validation aggregated plot ─────────────────────────────────────────────────


def _plot_val_scatter_agg(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    output_path: str | Path | None,
) -> None:
    """One subplot per task category, dots = per-dataset mean EM."""
    run_names = list(runs.keys())
    colours = {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(run_names)}

    merged = pd.concat([df for df, _ in runs.values()], ignore_index=True)
    per_dataset_scores = _per_dataset_mean_scores(merged, run_names)

    present = set(per_dataset_scores["dataset"].unique())
    categories = [(name, [d for d in ds if d in present]) for name, ds in VAL_CATEGORIES]
    categories = [(name, ds) for name, ds in categories if ds]

    if not categories:
        raise ValueError("No recognised validation datasets found in the run data.")

    n_cats = len(categories)
    n_cols = math.ceil(n_cats / 2)
    n_rows = 2

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(max(3.0 * n_cols, 8), 7),
        gridspec_kw={"hspace": 0.6, "wspace": 0.4},
    )
    axes = np.atleast_2d(axes).reshape(n_rows, n_cols)

    for i, (cat_name, cat_datasets) in enumerate(categories):
        row, col = divmod(i, n_cols)
        _draw_val_category_agg(axes[row, col], cat_name, cat_datasets, per_dataset_scores, run_names, colours)

    for i in range(n_cats, n_rows * n_cols):
        row, col = divmod(i, n_cols)
        axes[row, col].set_visible(False)

    _add_legend(fig, run_names, colours)

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved validation aggregated scatter plot to {output_path}")
    else:
        plt.show()

    plt.close(fig)
