"""
Prompt robustness delta dot plot generator.
Reads model names, methods, and settings from cfgs/main_experiments.yaml.

Usage:
    python scripts/plots/build_robustness_grid_plot.py --config cfgs/main_experiments.yaml [key=value ...]
    python scripts/plots/build_robustness_grid_plot.py --config cfgs/main_experiments.yaml metric=rougeL
    python scripts/plots/build_robustness_grid_plot.py --config cfgs/main_experiments.yaml aggregate=true
"""

from __future__ import annotations

import re
import sys
import warnings
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from torchtune import config

# Canonical names, shared across all plot scripts (re-exported here for back-compat).
from scripts.plots.labels import METHOD_LABELS, METRIC_LABELS, MODEL_LABELS
from src.eval.compare_runs import get_bootstrap_results, load_runs, resolve_plot_path

STAR_FONT = FontProperties(family="DejaVu Sans")

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

COLORS = {
    "avg": "#378ADD",
    "best": "#639922",
    "worst": "#D85A30",
    "star": "#c8960c",
    "bar_pos": "#378ADD",
    "bar_neg": "#D85A30",
}

ALPHA_BAR = 0.20
ALPHA_LINE = 0.45
MARKER_SIZE = 7
SPAN_LW = 1.2
REF_LW_AVG = 1.5
REF_LW_COL = 1.8

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
    }
)

# ---------------------------------------------------------------------------
# Core drawing
# ---------------------------------------------------------------------------


def _draw_panel(
    ax,
    model_name: str,
    data: dict,
    show_ylabel: bool,
    show_xlabel: bool,
    metric_label: str = "em",
    x_lim: tuple = (-0.32, 0.22),
) -> None:
    baseline = data["baseline"]
    methods = data["methods"]
    # `baseline` is the reference (single-template average); it drives the zero/best/worst
    # reference lines but is not drawn as its own row. The single templates appear as rows.
    rows = methods
    n = len(rows)

    b_avg = baseline["avg"]

    def deltas(run):
        return run["avg"] - b_avg, run["best"] - b_avg, run["worst"] - b_avg

    x_min, x_max = x_lim
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.5, n - 0.5)
    ax.invert_yaxis()

    ref_kw = dict(linestyle="--", zorder=1)
    ax.axvline(0, color=COLORS["avg"], lw=REF_LW_AVG, alpha=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.axvline(baseline["best"] - b_avg, color=COLORS["best"], lw=REF_LW_COL, alpha=ALPHA_LINE, **ref_kw)
    ax.axvline(baseline["worst"] - b_avg, color=COLORS["worst"], lw=REF_LW_COL, alpha=ALPHA_LINE, **ref_kw)

    for i, run in enumerate(rows):
        d_avg, d_best, d_worst = deltas(run)
        is_baseline = run is baseline

        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="black", alpha=0.025, zorder=0)

        if not is_baseline:
            bar_color = COLORS["bar_pos"] if d_avg >= 0 else COLORS["bar_neg"]
            ax.barh(i, d_avg, left=0, height=0.22, color=bar_color, alpha=ALPHA_BAR, zorder=2)

        ax.plot([d_worst, d_best], [i, i], color="black", alpha=0.18, lw=SPAN_LW, linestyle=(0, (3, 2)), zorder=3)
        for x_end in [d_worst, d_best]:
            ax.plot([x_end, x_end], [i - 0.12, i + 0.12], color="gray", lw=1.0, zorder=3)

        ms = MARKER_SIZE
        ax.scatter(d_worst, i, marker="v", s=ms**2, color=COLORS["worst"], zorder=4, linewidths=0)
        ax.scatter(d_best, i, marker="s", s=ms**2, color=COLORS["best"], zorder=4, linewidths=0)
        ax.scatter(d_avg, i, marker="o", s=ms**2, color=COLORS["avg"], zorder=5, linewidths=0)

        if not is_baseline:
            lbl = f"{d_avg * 100:+.1f}"
            xoff = 0.008 if d_avg >= 0 else -0.008
            ha = "left" if d_avg >= 0 else "right"
            ax.text(d_avg + xoff, i, lbl, va="center", ha=ha, fontsize=12, color="#555555", zorder=6)

        star_kw = dict(va="bottom", ha="center", fontsize=12, color=COLORS["star"], zorder=6, fontproperties=STAR_FONT)
        star_yoff = i - 0.10
        if run.get("sig_avg"):
            ax.text(d_avg, star_yoff, "★", **star_kw)
        if run.get("sig_best"):
            ax.text(d_best, star_yoff, "★", **star_kw)
        if run.get("sig_worst"):
            ax.text(d_worst, star_yoff, "★", **star_kw)

    ax.set_yticks(range(n))
    ax.set_yticklabels([r["label"] for r in rows] if show_ylabel else [""] * n, fontsize=18)

    tick_lo = np.ceil(x_min / 0.10) * 0.10
    tick_hi = np.floor(x_max / 0.10) * 0.10
    x_ticks = np.round(np.arange(tick_lo, tick_hi + 0.001, 0.10), 10)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([("0" if t == 0 else f"{t * 100:+.0f}") for t in x_ticks], fontsize=12)
    if show_xlabel:
        ax.set_xlabel(f"Δ {metric_label}", fontsize=18)
    ax.xaxis.set_tick_params(length=3)
    ax.yaxis.set_tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="black", alpha=0.06, linewidth=0.8, zorder=0)
    ax.set_title(MODEL_LABELS.get(model_name, model_name), fontsize=18, fontweight="normal")


_DASHED_LINE_CAPTION = "Dashed lines: mean avg/best/worst across single-template runs"


def _legend_handles(show_sig: bool = True) -> list:
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["avg"], markersize=6, label="avg"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=COLORS["best"], markersize=6, label="best template"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor=COLORS["worst"], markersize=6, label="worst template"),
    ]
    if show_sig:
        handles.append(
            Line2D([0], [0], marker="*", color=COLORS["star"], markersize=9, linestyle="None", label="stat. best in metric")
        )
    return handles


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_model_data(model_data: dict) -> dict:
    """Average avg/best/worst across all models into a single entry for plot_model."""
    models = list(model_data.values())
    n = len(models)
    first = models[0]

    def mean_field(entries, field):
        return sum(e[field] for e in entries) / n

    baseline_entries = [m["baseline"] for m in models]
    baseline = {
        "label": first["baseline"]["label"],
        "avg": mean_field(baseline_entries, "avg"),
        "best": mean_field(baseline_entries, "best"),
        "worst": mean_field(baseline_entries, "worst"),
        "sig_avg": False,
        "sig_best": False,
        "sig_worst": False,
    }

    methods = []
    for i, label in enumerate([m["label"] for m in first["methods"]]):
        method_entries = [m["methods"][i] for m in models]
        methods.append(
            {
                "label": label,
                "avg": mean_field(method_entries, "avg"),
                "best": mean_field(method_entries, "best"),
                "worst": mean_field(method_entries, "worst"),
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            }
        )

    return {"baseline": baseline, "methods": methods}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _compute_x_lim(model_data: dict, label_pad: float = 0.04, margin: float = 0.015) -> tuple:
    """Compute tight x limits from the actual data across all panels."""
    lo, hi = 0.0, 0.0
    for data in model_data.values():
        b_avg = data["baseline"]["avg"]
        for run in [data["baseline"]] + data["methods"]:
            lo = min(lo, run["worst"] - b_avg)
            hi = max(hi, run["best"] - b_avg)
            hi = max(hi, run["avg"] - b_avg + label_pad)
    return lo - margin, hi + margin


def plot_grid(model_data: dict, output_path: str = "robustness_grid.pdf", metric_label: str = "em") -> None:
    """Render all models in a 2×2 grid with a single shared legend."""
    items = list(model_data.items())
    max_n = max(len(d["methods"]) + 1 for _, d in items)
    panel_h = 0.40 * max_n + 0.8
    x_lim = _compute_x_lim(model_data)

    ncols = 2
    nrows = -(-len(items) // ncols)  # ceil division
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, panel_h * nrows + 1.2), squeeze=False)
    axes = axes.flatten()

    for idx, (model_name, data) in enumerate(items):
        _draw_panel(
            axes[idx],
            model_name,
            data,
            show_ylabel=(idx % ncols == 0),
            show_xlabel=True,
            metric_label=metric_label,
            x_lim=x_lim,
        )
    for idx in range(len(items), len(axes)):
        axes[idx].set_visible(False)

    fig.legend(handles=_legend_handles(), fontsize=18, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=4, frameon=False)
    fig.text(0.5, -0.015, _DASHED_LINE_CAPTION, fontsize=18, color="#555555", ha="center", style="italic")
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=3.0, w_pad=2.5)

    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {output_path}")
    plt.close(fig)


def plot_model(model_name: str, data: dict, output_path: Optional[str] = None, metric_label: str = "em") -> None:
    """Render a single model panel (standalone use)."""
    n = len(data["methods"]) + 1
    fig_h = 0.55 * n + 1.0
    fig, ax = plt.subplots(figsize=(7, fig_h))

    _draw_panel(ax, model_name, data, show_ylabel=True, show_xlabel=True, metric_label=metric_label)
    fig.legend(
        handles=_legend_handles(show_sig=False), fontsize=18, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False
    )
    fig.text(0.5, -0.02, _DASHED_LINE_CAPTION, fontsize=18, color="#555555", ha="center", style="italic")

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = resolve_plot_path(output_path, f"{model_name}_robustness.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    print(f"Saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

_CI_STATS = {"avg", "best_template", "worst_template"}

# Single-template runs (single_0, single_1, ...). Their averaged avg/best/worst form the
# delta-zero reference, and each single is also drawn as its own row at the bottom.
_SINGLE_TEMPLATE_RE = re.compile(r"^single_\d+$")


def _build_model_entry(
    model_name: str,
    experiment_name: str,
    split: str,
    template_mode: str,
    baseline_method: str,
    methods: list[str],
    runs: dict,
    metric: str,
    calculate_ci: bool,
    overwrite_significance: bool = False,
) -> dict:
    stats = [
        "avg",
        "std",
        "worst_template",
        "best_template",
        "solvability",
        "robustness_rate",
        "conditional_robustness",
        "local_variance",
        "conditional_local_variance",
    ]
    rows = []
    merged_scores_list = []
    for run_name, (run_scores, summary) in runs.items():
        merged_scores_list.append(run_scores)
        row = {"run": run_name}
        s = summary["overall"][metric]
        for stat in stats:
            row[f"{metric}_{stat}"] = s.get(stat)
        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("run")
    merged_scores = pd.concat(merged_scores_list, ignore_index=True)

    best_groups: dict[str, set[str]] = {}
    if calculate_ci:
        for stat in _CI_STATS:
            best_groups[stat] = get_bootstrap_results(
                experiment_name,
                split,
                template_mode,
                stat,
                metric,
                summary_df,
                merged_scores,
                overwrite_significance=overwrite_significance,
            )

    def make_entry(method: str) -> dict:
        run_name = f"{model_name}_{method}"
        s = summary_df.loc[run_name]
        return {
            "label": METHOD_LABELS.get(method, method),
            "avg": s[f"{metric}_avg"],
            "best": s[f"{metric}_best_template"],
            "worst": s[f"{metric}_worst_template"],
            "sig_avg": run_name in best_groups.get("avg", set()),
            "sig_best": run_name in best_groups.get("best_template", set()),
            "sig_worst": run_name in best_groups.get("worst_template", set()),
        }

    single_methods = [m for m in methods if _SINGLE_TEMPLATE_RE.match(m) and f"{model_name}_{m}" in runs]
    other_methods = [
        m for m in methods if not _SINGLE_TEMPLATE_RE.match(m) and m != baseline_method and f"{model_name}_{m}" in runs
    ]
    other_entries = [make_entry(m) for m in other_methods]
    single_entries = [make_entry(m) for m in single_methods]

    if single_entries:
        n_single = len(single_entries)
        baseline = {
            "label": "Single template (avg)",
            "avg": sum(e["avg"] for e in single_entries) / n_single,
            "best": sum(e["best"] for e in single_entries) / n_single,
            "worst": sum(e["worst"] for e in single_entries) / n_single,
            "sig_avg": False,
            "sig_best": False,
            "sig_worst": False,
        }
        # Other methods on top, the single templates grouped at the bottom.
        method_rows = other_entries + single_entries
    else:
        # Fallback (no single_N runs): keep the configured baseline as the bottom row.
        baseline = make_entry(baseline_method)
        method_rows = other_entries + [baseline]

    return {
        "baseline": baseline,
        "methods": method_rows,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@config.parse
def main(cfg: DictConfig) -> None:
    experiment_name: str = cfg.get("experiment_name", "default")
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    baseline_method: str = cfg.get("baseline_method", "single_1")
    overwrite: bool = cfg.get("overwrite", False)
    metric: str = cfg.get("metric", "rank_acc")
    split: str = cfg.get("split", "test")
    calculate_ci: bool = cfg.get("calculate_ci", True)
    overwrite_significance: bool = cfg.get("overwrite_significance", False)
    aggregate: bool = cfg.get("aggregate", False)
    output: Optional[str] = cfg.get("output", None)
    template_mode: str = cfg.get("template_mode", "all")

    metric_label = METRIC_LABELS.get(metric, metric)
    suffix = f"_{experiment_name}_{template_mode}_{split}_{metric}"

    model_data: dict = {}
    for model_name in model_names:
        print(f"\n{'=' * 60}\nModel: {model_name}\n{'=' * 60}")
        run_specs = [f"{model_name}_{m}" for m in methods]
        runs = load_runs(
            run_specs,
            {
                "model_name": model_name,
                "split": split,
                "overwrite": overwrite,
                "template_mode": template_mode,
            },
        )
        baseline_run = f"{model_name}_{baseline_method}"
        if baseline_run not in runs:
            warnings.warn(f"Baseline run '{baseline_run}' not found, skipping model.")
            continue
        model_data[model_name] = _build_model_entry(
            model_name,
            experiment_name,
            split,
            template_mode,
            baseline_method,
            methods,
            runs,
            metric,
            calculate_ci,
            overwrite_significance,
        )

    if not model_data:
        warnings.warn("No model data found, nothing to plot.")
        return

    if aggregate:
        out = resolve_plot_path(output, f"robustness_grid{suffix}_aggregate.pdf")
        plot_model("All Models (avg)", aggregate_model_data(model_data), output_path=out, metric_label=metric_label)
    else:
        out = resolve_plot_path(output, f"robustness_grid{suffix}.pdf")
        plot_grid(model_data, output_path=out, metric_label=metric_label)


if __name__ == "__main__":
    sys.exit(main())
