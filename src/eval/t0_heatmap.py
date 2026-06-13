"""Heatmap of per-template score deviations from a baseline run.

Layout (left → right):
  • Baseline score column  — blue (Blues colormap, 0–100 pp)
  • Deviation columns      — red/yellow/green (RdYlGn, diverging around 0)

Rows are (dataset, template) pairs ordered by task category.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from src.eval.t0_scatter_plot import (
    CATEGORIES,
    DATASET_LABEL,
    VAL_CATEGORIES,
    _per_template_scores,
)

_CAT_COLORS = [
    "#4878CF",
    "#D65F5F",
    "#6ACC65",
    "#B47CC7",
    "#C4AD66",
    "#77BEDB",
    "#F0A500",
    "#8C564B",
]


def _ordered_pairs(
    template_scores: pd.DataFrame,
    categories: list[tuple[str, list[str]]],
    present: set[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, int, int]]]:
    """Return (dataset, template) pairs in category order and span of each category.

    Returns:
        ordered: list of (dataset_key, template_name).
        cat_spans: list of (category_name, first_row_idx, last_row_idx_exclusive).
    """
    ordered: list[tuple[str, str]] = []
    cat_spans: list[tuple[str, int, int]] = []
    seen: set[tuple[str, str]] = set()

    for cat_name, datasets in categories:
        start = len(ordered)
        for ds in datasets:
            if ds not in present:
                continue
            ds_tmpls = sorted(template_scores[template_scores["dataset"] == ds]["template"].unique())
            for tmpl in ds_tmpls:
                pair = (ds, tmpl)
                if pair not in seen:
                    ordered.append(pair)
                    seen.add(pair)
        if len(ordered) > start:
            cat_spans.append((cat_name, start, len(ordered)))

    extra_start = len(ordered)
    for _, row in template_scores[["dataset", "template"]].drop_duplicates().sort_values(["dataset", "template"]).iterrows():
        pair = (row["dataset"], row["template"])
        if pair not in seen:
            ordered.append(pair)
            seen.add(pair)
    if len(ordered) > extra_start:
        cat_spans.append(("Other", extra_start, len(ordered)))

    return ordered, cat_spans


def _build_matrices(
    template_scores: pd.DataFrame,
    ordered: list[tuple[str, str]],
    run_names: list[str],
    baseline_run: str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Build baseline and deviation matrices.

    Returns:
        baseline_col: (n_rows, 1) raw scores for baseline_run (pp).
        dev_matrix:   (n_rows, n_display) deviations vs baseline (pp).
        display_runs: run names without baseline_run.
        vlim:         95th-percentile of |deviations|, rounded up to nearest 5 pp.
    """
    pivot = template_scores.pivot_table(
        index=["dataset", "template"],
        columns="run",
        values=metric,
        aggfunc="mean",
    )
    idx = pd.MultiIndex.from_tuples(ordered, names=["dataset", "template"])
    pivot = pivot.reindex(index=idx, columns=run_names)

    baseline_col = pivot[[baseline_run]].to_numpy(dtype=float)

    deviations = pivot.subtract(pivot[baseline_run], axis=0)
    display_runs = [r for r in run_names if r != baseline_run]
    dev_matrix = deviations[display_runs].to_numpy(dtype=float)

    finite = np.abs(dev_matrix[np.isfinite(dev_matrix)])
    p95 = float(np.percentile(finite, 95)) if len(finite) else 5.0
    vlim = max(5.0, np.ceil(p95 / 5) * 5)

    return baseline_col, dev_matrix, display_runs, vlim


def _draw_separators(
    ax: plt.Axes,
    ordered: list[tuple[str, str]],
    cat_spans: list[tuple[str, int, int]],
) -> None:
    """Dataset and category separator lines, identical on both axes."""
    prev_ds = None
    for i, (ds, _) in enumerate(ordered):
        if ds != prev_ds and i > 0:
            ax.axhline(i - 0.5, color="white", linewidth=3.0, zorder=3)
            ax.axhline(i - 0.5, color="#333333", linewidth=0.8, alpha=0.5, zorder=4)
        prev_ds = ds

    for ci, (_, start, _end) in enumerate(cat_spans):
        color = _CAT_COLORS[ci % len(_CAT_COLORS)]
        if start > 0:
            ax.axhline(start - 0.5, color="white", linewidth=5.0, zorder=5)
            ax.axhline(start - 0.5, color=color, linewidth=1.5, alpha=0.8, zorder=6)


def plot_t0_heatmap(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    output_path: str | Path | None = None,
    metric: str = "em",
    split: str = "test",
    title: str | None = None,
    baseline: str | None = None,
) -> None:
    """Draw a two-panel heatmap: baseline scores (blue) + per-method deviations (RdYlGn).

    Args:
        runs: mapping run_name -> (scores_df, summary_dict), same as plot_t0_scatter.
        output_path: save path; show interactively if None.
        metric: "em" or "rougeL".
        split: "test" or "val" — selects which category grouping to use.
        title: optional figure title, e.g. the model name.
        baseline: run name to use as reference; defaults to the first run.
    """
    run_names = list(runs.keys())
    baseline_run = baseline if baseline in runs else run_names[0]

    merged = pd.concat([df for df, _ in runs.values()], ignore_index=True)
    template_scores = _per_template_scores(merged, run_names, metric)

    categories = CATEGORIES if split == "test" else VAL_CATEGORIES
    present = set(template_scores["dataset"].unique())

    ordered, cat_spans = _ordered_pairs(template_scores, categories, present)
    if not ordered:
        raise ValueError("No recognised datasets found in the run data.")

    n_rows = len(ordered)
    baseline_col, dev_matrix, display_runs, vlim = _build_matrices(template_scores, ordered, run_names, baseline_run, metric)
    n_dev = len(display_runs)

    norm_dev = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    ylabels = [f"{DATASET_LABEL.get(ds, ds)} / {tmpl}" for ds, tmpl in ordered]

    # Figure: 1 baseline column + n_dev deviation columns, equal width per column
    col_w = max(1.2, min(2.5, 12.0 / max(n_dev + 1, 1)))
    fig_width = (n_dev + 1) * col_w + 5.5
    fig_height = max(8, n_rows * 0.22 + 2.5)

    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, n_dev], wspace=0.04)
    ax_base = fig.add_subplot(gs[0])
    ax_dev = fig.add_subplot(gs[1], sharey=ax_base)

    # ── Baseline column (Blues) ────────────────────────────────────────────────
    im_base = ax_base.imshow(baseline_col, aspect="auto", cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
    for i, val in enumerate(baseline_col[:, 0]):
        if np.isfinite(val):
            text_color = "white" if val > 55 else "#222222"
            ax_base.text(0, i, f"{val:.0f}", ha="center", va="center", fontsize=5.5, color=text_color)
    ax_base.set_xticks([0])
    ax_base.set_xticklabels(["Baseline\nscore (%)"], rotation=0, ha="center", fontsize=8)
    ax_base.xaxis.set_ticks_position("top")
    ax_base.xaxis.set_label_position("top")
    ax_base.set_yticks(np.arange(n_rows))
    ax_base.set_yticklabels(ylabels, fontsize=6.5)
    ax_base.tick_params(axis="y", length=0)

    # ── Deviation columns (RdYlGn) ─────────────────────────────────────────────
    im_dev = ax_dev.imshow(dev_matrix, aspect="auto", cmap="RdYlGn", norm=norm_dev, interpolation="nearest")
    ax_dev.set_xticks(np.arange(n_dev))
    ax_dev.set_xticklabels(display_runs, rotation=40, ha="left", fontsize=9)
    ax_dev.xaxis.set_ticks_position("top")
    ax_dev.xaxis.set_label_position("top")
    plt.setp(ax_dev.get_yticklabels(), visible=False)
    ax_dev.tick_params(axis="y", length=0)

    # ── Separators on both axes ────────────────────────────────────────────────
    _draw_separators(ax_base, ordered, cat_spans)
    _draw_separators(ax_dev, ordered, cat_spans)

    # ── Category labels to the right of the deviation panel ───────────────────
    for ci, (cat_name, start, end) in enumerate(cat_spans):
        color = _CAT_COLORS[ci % len(_CAT_COLORS)]
        ax_dev.text(
            n_dev - 0.5 + 0.4,
            (start + end - 1) / 2,
            cat_name,
            transform=ax_dev.transData,
            ha="left",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=color,
            clip_on=False,
        )

    # ── Colorbars (both on the right) ─────────────────────────────────────────
    cbar_dev = fig.colorbar(im_dev, ax=ax_dev, shrink=0.35, pad=0.02)
    cbar_dev.set_label(f"Δ {metric.upper()} (pp)", fontsize=9)
    cbar_dev.ax.tick_params(labelsize=8)

    cbar_base = fig.colorbar(im_base, ax=ax_dev, shrink=0.35, pad=0.12)
    cbar_base.set_label("Baseline score (%)", fontsize=8)
    cbar_base.ax.tick_params(labelsize=7)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)

    plt.tight_layout()

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved heatmap to {output_path}")
    else:
        plt.show()
    plt.close(fig)
