"""
Local–global variance frontier plot.

Scatter of *global* template variance (x, `Var_t(m_t)` — how far a method's per-template mean
scores spread) vs *local* per-example variance (y, `mean_i Var_t(s_it)` — how much a single
example's score swings across templates). Both are "lower = more robust", so the Pareto-optimal
set minimizes *both* axes and sits toward the lower-left. One point per run, colored by method,
with the frontier connected by a line. Faceted 2×2 by model.

This is the variance-decomposition companion to build_frontier_plot.py: instead of trading
accuracy against robustness, it separates the two flavours of prompt sensitivity. A method that
is template-uniform on average (low global) can still be locally unstable per example (high
local), and vice versa.

Both variances are read straight from the per-dataset summary that build_results computes:
global = mean_d (template std_d)^2 and local = mean_d local_variance_d, the same macro-average
the summary tables use. This reproduces a manual parquet decomposition exactly, because the
per-dataset `std` / `local_variance` are computed over those very template means / per-example
variances. Use `rougeL` for the main figure; `rank_acc` (which saturates) goes to the appendix.

Pass `conditional=true` to swap the local (y) axis to `conditional_local_variance` — the per-example
variance restricted to *contested* examples (some templates succeed, some fail), the same robustness
quantity build_frontier_plot.py uses. The global (x) axis is unchanged. Datasets with no contested
examples are dropped from that run's macro-average.

Reads model names, methods, and settings from cfgs/experiments.yaml.

Usage:
    python src/eval/build_variance_frontier_plot.py --config cfgs/experiments.yaml metric=rougeL
    python src/eval/build_variance_frontier_plot.py --config cfgs/experiments.yaml metric=rank_acc  # appendix
    python src/eval/build_variance_frontier_plot.py --config cfgs/experiments.yaml conditional=true
    python src/eval/build_variance_frontier_plot.py --config cfgs/experiments.yaml split=val template_mode=majority
"""

from __future__ import annotations

import math
import sys
import warnings
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from torchtune import config

from src.eval.build_frontier_plot import (
    FRONTIER_COLOR,
    MARKER_SIZE,
    METHOD_COLORS,
    METHOD_SHORT,
    METRIC_LABEL,
)
from src.eval.build_paper_plot import METHOD_LABELS
from src.eval.compare_runs import load_runs, resolve_plot_path

# Importing build_frontier_plot already applies the shared serif rcParams; re-assert them here so
# this module is self-contained and independent of import order.
matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
    }
)


# ---------------------------------------------------------------------------
# Pareto frontier (minimize BOTH variances)
# ---------------------------------------------------------------------------


def _pareto_indices(global_vars: list[float], local_vars: list[float]) -> set[int]:
    """Indices of the non-dominated points when minimizing both global and local variance.

    Point i is dominated when some j is at least as good on both axes and strictly better on one.
    """
    n = len(global_vars)
    keep: set[int] = set()
    for i in range(n):
        dominated = any(
            (global_vars[j] <= global_vars[i] and local_vars[j] <= local_vars[i])
            and (global_vars[j] < global_vars[i] or local_vars[j] < local_vars[i])
            for j in range(n)
            if j != i
        )
        if not dominated:
            keep.add(i)
    return keep


# ---------------------------------------------------------------------------
# Variance decomposition
# ---------------------------------------------------------------------------


def _variance_decomposition(
    summary: dict, metric: str, local_stat: str = "local_variance"
) -> tuple[Optional[float], Optional[float]]:
    """Macro-averaged (global, local) variance for one run, read from its per-dataset summary.

    global = mean_d Var_t(m_t)  = mean over datasets of (template std)^2
    local  = mean_d local_var_d = mean over datasets of mean_i Var_t(s_it)

    `local_stat` selects the per-dataset local quantity: `local_variance` (over all examples) or
    `conditional_local_variance` (only over contested examples, where some templates succeed and
    some fail). Datasets without the requested stat (e.g. no contested examples) are skipped.

    Equivalent to decomposing the raw per-example parquet, since per-dataset `std` is the std of the
    template means and `local_variance` is the mean per-example variance across templates.
    """
    global_vars: list[float] = []
    local_vars: list[float] = []
    for ds_stats in summary["per_dataset"].values():
        s = ds_stats.get(metric)
        if not s:
            continue
        std, local_var = s.get("std"), s.get(local_stat)
        if std is None or local_var is None:
            continue
        global_vars.append(std**2)
        local_vars.append(local_var)
    if not global_vars:
        return None, None
    return float(np.mean(global_vars)), float(np.mean(local_vars))


# ---------------------------------------------------------------------------
# Core drawing
# ---------------------------------------------------------------------------


def _draw_panel(
    ax,
    model_name: str,
    entries: list[dict],
    show_xlabel: bool,
    show_ylabel: bool,
    annotate: bool,
    local_ylabel: str,
) -> None:
    global_vars = [e["global"] for e in entries]
    local_vars = [e["local"] for e in entries]
    front = _pareto_indices(global_vars, local_vars)

    # Pareto frontier line (sort by global variance so the connection follows the trade-off curve).
    front_sorted = sorted(front, key=lambda i: global_vars[i])
    if len(front_sorted) >= 2:
        ax.plot(
            [global_vars[i] for i in front_sorted],
            [local_vars[i] for i in front_sorted],
            color=FRONTIER_COLOR,
            lw=1.6,
            alpha=0.9,
            zorder=2,
            solid_capstyle="round",
        )

    for i, e in enumerate(entries):
        on_front = i in front
        ax.scatter(
            global_vars[i],
            local_vars[i],
            s=MARKER_SIZE**2,
            color=METHOD_COLORS.get(e["method"], "#888888"),
            edgecolors="black" if on_front else "none",
            linewidths=1.3 if on_front else 0,
            zorder=5 if on_front else 4,
        )
        if annotate:
            ax.annotate(
                METHOD_SHORT.get(e["method"], e["method"]),
                (global_vars[i], local_vars[i]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
                color="#333333",
                zorder=6,
            )

    # Limits with a margin; extra room on the right for annotation text. No axis inversion: both
    # variances are "lower is better", so the most robust methods sit toward the lower-left.
    x_lo, x_hi = min(global_vars), max(global_vars)
    y_lo, y_hi = min(local_vars), max(local_vars)
    x_pad = (x_hi - x_lo) * 0.12 + 1e-4
    y_pad = (y_hi - y_lo) * 0.18 + 1e-4
    ax.set_xlim(x_lo - x_pad, x_hi + 2.2 * x_pad)
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)

    if show_xlabel:
        ax.set_xlabel("Global variance  $\\mathrm{Var}_t(m_t)$  (↓ template-uniform)", fontsize=12)
    if show_ylabel:
        ax.set_ylabel(local_ylabel, fontsize=12)
    ax.xaxis.set_tick_params(length=3)
    ax.yaxis.set_tick_params(length=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="black", alpha=0.06, linewidth=0.8, zorder=0)
    ax.set_title(model_name, fontsize=14)


def _legend_handles(methods_present: list[str]) -> list:
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=METHOD_COLORS.get(m, "#888888"),
            markeredgecolor="none",
            markersize=7,
            label=METHOD_LABELS.get(m, m),
        )
        for m in methods_present
    ]
    handles.append(Line2D([0], [0], color=FRONTIER_COLOR, lw=1.6, label="Pareto frontier (min both)"))
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=7,
            label="On frontier",
        )
    )
    return handles


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plot_grid(
    model_data: dict[str, list[dict]],
    output_path: str,
    metric_label: str,
    methods_present: list[str],
    split: str,
    annotate: bool,
    local_ylabel: str,
    title_prefix: str,
) -> None:
    """Render all models in a (up to) 2-column grid with a single shared legend."""
    items = list(model_data.items())
    n = len(items)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.3 * nrows), squeeze=False)

    for idx, (model_name, entries) in enumerate(items):
        r, c = divmod(idx, ncols)
        _draw_panel(
            axes[r][c],
            model_name,
            entries,
            show_xlabel=(r == nrows - 1),
            show_ylabel=(c == 0),
            annotate=annotate,
            local_ylabel=local_ylabel,
        )

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    ncol = min(len(methods_present) + 2, 6)
    fig.legend(
        handles=_legend_handles(methods_present),
        fontsize=11,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
        ncol=ncol,
        frameon=False,
    )
    fig.suptitle(f"{title_prefix} — {metric_label}, {split}", fontsize=15)
    fig.tight_layout(rect=(0, 0.08, 1, 0.99))
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@config.parse
def main(cfg: DictConfig) -> None:
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    overwrite: bool = cfg.get("overwrite", False)
    metric: str = cfg.get("metric", "rougeL")
    split: str = cfg.get("split", "test")
    template_mode: str = cfg.get("template_mode", "all")
    annotate: bool = cfg.get("annotate", True)
    conditional: bool = cfg.get("conditional", False)
    output: Optional[str] = cfg.get("output", None)

    # `conditional` swaps the local (y) axis from the variance over all examples to the variance over
    # only the contested examples (some templates succeed, some fail). The global (x) axis is unchanged.
    local_stat = "conditional_local_variance" if conditional else "local_variance"
    local_ylabel = ("Conditional local variance" if conditional else "Local variance") + "  (↓ per-example robust)"
    title_prefix = "Conditional local vs. global variance" if conditional else "Local vs. global variance"

    metric_label = METRIC_LABEL.get(metric, metric)
    suffix = f"_{template_mode}_{split}_{metric}" + ("_conditional" if conditional else "")

    model_data: dict[str, list[dict]] = {}
    methods_seen: set[str] = set()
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

        entries: list[dict] = []
        for m in methods:
            run_name = f"{model_name}_{m}"
            if run_name not in runs:
                continue
            _, summary = runs[run_name]
            global_var, local_var = _variance_decomposition(summary, metric, local_stat)
            if global_var is None or local_var is None:
                warnings.warn(f"Run '{run_name}' has no per-dataset {local_stat} for {metric}, skipping point.")
                continue
            entries.append(
                {
                    "method": m,
                    "label": METHOD_LABELS.get(m, m),
                    "global": global_var,
                    "local": local_var,
                }
            )
            methods_seen.add(m)

        if entries:
            model_data[model_name] = entries
        else:
            warnings.warn(f"No usable runs for model '{model_name}', skipping panel.")

    if not model_data:
        warnings.warn("No model data found, nothing to plot.")
        return

    methods_present = [m for m in methods if m in methods_seen]
    out = resolve_plot_path(output, f"variance_frontier{suffix}.pdf")
    plot_grid(model_data, out, metric_label, methods_present, split, annotate, local_ylabel, title_prefix)


if __name__ == "__main__":
    sys.exit(main())
