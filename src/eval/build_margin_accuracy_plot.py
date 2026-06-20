"""
Cross-template metric vs. accuracy scatter.

For each model, one point per method: x = a cross-template metric (hidden-state
margin or JS divergence, gen or lm view, test or val split), y = a ROUGE-L
statistic (test split). Cross-template metrics only exist for template_mode=majority
runs, so this script always loads majority-mode results (see build_ppcl_coin_plots.py).

x-axis is configurable via:
    x_metric=margin|js_div   (default: margin)
    x_view=gen|lm            (default: gen)
    x_split=test|val         (default: same as `split`, i.e. test)

y-axis is configurable via:
    y_stat=avg|clv           (default: avg). avg = mean ROUGE-L; clv = conditional
                             local variance (lower = more robust, see build_frontier_plot.py).
    invert_y=true|false      (default: true when y_stat=clv) flips the y-axis so up = more
                             robust, matching build_frontier_plot. Note this makes the visual
                             trend oppose the (raw-value) Spearman rho sign.

CoIN is drawn with a distinct (starred/ringed) marker and excluded from the OLS
trend line fit on the remaining 9 methods. Each panel reports Spearman rho for
all 10 points and for the 9 non-CoIN/PPCL points; the gap between the two is the
quantified CoIN/PPCL effect.

Axes are NOT shared across panels: the cross-template metric scale and ROUGE-L
band both differ by model, so each panel auto-zooms to its own data with a small
pad.

The CoIN residual drop-line annotation (its margin/accuracy deviation from the
fit) is only drawn for the default x_metric=margin, x_view=gen, x_split=test
configuration, in the RESIDUAL_PANEL model -- the wording is specific to that
story and the lm margin/JS views have their own artifacts (e.g. CoIN's ~0.78 lm
margin) that would make the same annotation misleading.

Usage:
    python src/eval/build_margin_accuracy_plot.py --config cfgs/experiments.yaml
    python src/eval/build_margin_accuracy_plot.py --config cfgs/experiments.yaml x_metric=js_div x_view=gen x_split=val
    python src/eval/build_margin_accuracy_plot.py --config cfgs/experiments.yaml y_stat=clv
    python src/eval/build_margin_accuracy_plot.py --config cfgs/experiments.yaml output=margin_vs_rougeL.pdf
"""

from __future__ import annotations

import sys
import warnings
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from torchtune import config

from src.eval.build_frontier_plot import METHOD_COLORS
from src.eval.build_paper_plot import METHOD_LABELS
from src.eval.compare_runs import load_runs, resolve_plot_path

ACC_METRIC = "rougeL"

# y-axis statistic, read as a sub-key of summary["overall"][ACC_METRIC]:
#   avg -> mean ROUGE-L (default); clv -> conditional local variance (lower = more robust,
#   see build_frontier_plot.py).
Y_STAT_KEY: dict[str, str] = {
    "avg": "avg",
    "clv": "conditional_local_variance",
}
Y_STAT_LABELS: dict[str, str] = {
    "avg": "avg ROUGE-L",
    "clv": "cond. local variance",
}

X_METRIC_LABELS: dict[str, str] = {
    "margin": "hidden-state margin",
    "js_div": "JS divergence",
}

MS = 7  # regular marker size
MS_OUTLIER = 13  # outlier star marker size

# Panel in which the outlier residual (drop-line to the fitted trend) is annotated.
RESIDUAL_PANEL = "Qwen-8B"

OUTLIER_METHOD: dict[str, str] = {
    "margin": "coin",
    "js_div": "ppcl",
}
RESIDUAL_LABEL: dict[str, str] = {
    "margin": "high margin, accuracy on par\nwith data methods",
    "js_div": "low JS div., accuracy on par\nwith data methods",
}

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
# Stats
# ---------------------------------------------------------------------------


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, computed without scipy."""
    rx = pd.Series(x).rank()
    ry = pd.Series(y).rank()
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------------------
# Core drawing
# ---------------------------------------------------------------------------


def _draw_panel(
    ax,
    model_name: str,
    entries: list[dict],
    x_label: str,
    y_label: str,
    outlier_method: str,
    residual_label: str,
    show_residual: bool,
    invert_y: bool,
    show_xlabel: bool,
    show_ylabel: bool,
) -> None:
    others = [e for e in entries if e["method"] != outlier_method]
    outlier = next((e for e in entries if e["method"] == outlier_method), None)

    xs = np.array([e["x"] for e in entries])
    ys = np.array([e["y"] for e in entries])
    x_pad = (xs.max() - xs.min()) * 0.10 or 0.01
    y_pad = (ys.max() - ys.min()) * 0.10 or 0.01
    x_lo, x_hi = xs.min() - x_pad, xs.max() + x_pad
    y_lo, y_hi = ys.min() - y_pad, ys.max() + y_pad
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    # OLS trend line on the non-CoIN points only.
    slope = intercept = None
    if len(others) >= 2:
        ox = np.array([e["x"] for e in others])
        oy = np.array([e["y"] for e in others])
        slope, intercept = np.polyfit(ox, oy, 1)
        line_x = np.array([x_lo, x_hi])
        ax.plot(line_x, slope * line_x + intercept, color="#333333", lw=1.4, alpha=0.8, zorder=2)

    for e in entries:
        color = METHOD_COLORS.get(e["method"], "#888888")
        if e["method"] == outlier_method:
            ax.scatter(e["x"], e["y"], marker="*", s=MS_OUTLIER**2, color=color, edgecolors="black", linewidths=0.8, zorder=5)
        else:
            ax.scatter(e["x"], e["y"], marker="o", s=MS**2, color=color, edgecolors="none", zorder=4)

    # Residual drop-line from the outlier to the fitted trend, only in the most dramatic panel.
    if show_residual and model_name == RESIDUAL_PANEL and outlier is not None and slope is not None:
        fitted_y = slope * outlier["x"] + intercept
        ax.plot(
            [outlier["x"], outlier["x"]], [outlier["y"], fitted_y], color="#7a7a76", lw=1.0, linestyle=(0, (2, 2)), zorder=3
        )
        ax.annotate(
            residual_label,
            xy=(outlier["x"], outlier["y"]),
            xytext=(8, -28),
            textcoords="offset points",
            fontsize=9,
            color="#555555",
            ha="left",
            va="top",
            arrowprops=dict(arrowstyle="-", color="#7a7a76", lw=0.8, shrinkA=2, shrinkB=2),
            zorder=6,
        )

    # rho annotation box in an empty corner (top-left, given the positive trend).
    rho_all = _spearman(xs, ys)
    rho_no_outlier = (
        _spearman(np.array([e["x"] for e in others]), np.array([e["y"] for e in others])) if others else float("nan")
    )
    excl_label = METHOD_LABELS.get(outlier_method, outlier_method)
    text = f"ρ = {rho_all:+.2f} (all)\nρ = {rho_no_outlier:+.2f} (no {excl_label})"
    ax.text(
        0.03,
        0.97,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2.5),
        zorder=7,
    )

    if invert_y:
        ax.invert_yaxis()  # low variance (more robust) ends up at the top, matching build_frontier_plot

    if show_xlabel:
        ax.set_xlabel(x_label, fontsize=12)
    if show_ylabel:
        ax.set_ylabel(y_label, fontsize=12)
    ax.xaxis.set_tick_params(length=3)
    ax.yaxis.set_tick_params(length=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="black", alpha=0.06, linewidth=0.8, zorder=0)
    ax.set_title(model_name, fontsize=14)
    ax.set_box_aspect(1)


def _legend_handles(methods_present: list[str], outlier_method: str) -> list:
    outlier_label = METHOD_LABELS.get(outlier_method, outlier_method)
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
        if m != outlier_method
    ]
    if outlier_method in methods_present:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="None",
                markerfacecolor=METHOD_COLORS.get(outlier_method, "#888888"),
                markeredgecolor="black",
                markersize=11,
                label=f"{outlier_label} (excl. from fit)",
            )
        )
    handles.append(Line2D([0], [0], color="#333333", lw=1.4, label=f"OLS fit (no {outlier_label})"))
    return handles


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plot_grid(
    model_data: dict[str, list[dict]],
    output_path: str,
    x_label: str,
    y_label: str,
    outlier_method: str,
    residual_label: str,
    show_residual: bool,
    invert_y: bool,
    methods_present: list[str],
) -> None:
    items = list(model_data.items())
    n = len(items)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 9.6))
    axes = axes.flatten()

    for idx, (model_name, entries) in enumerate(items):
        r, c = divmod(idx, 2)
        _draw_panel(
            axes[idx],
            model_name,
            entries,
            x_label,
            y_label,
            outlier_method,
            residual_label,
            show_residual,
            invert_y,
            show_xlabel=(r == 1),
            show_ylabel=(c == 0),
        )

    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    ncol = min(len(methods_present) + 1, 6)
    fig.legend(
        handles=_legend_handles(methods_present, outlier_method),
        fontsize=11,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
        ncol=ncol,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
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
    y_split: str = cfg.get("split", "test")
    y_stat: str = cfg.get("y_stat", "avg")
    x_kind: str = cfg.get("x_metric", "margin")
    x_view: str = cfg.get("x_view", "gen")
    x_split: str = cfg.get("x_split", y_split)
    output: Optional[str] = cfg.get("output", None)

    if x_kind not in X_METRIC_LABELS:
        raise ValueError(f"x_metric must be one of {list(X_METRIC_LABELS)}, got '{x_kind}'")
    if x_view not in ("gen", "lm"):
        raise ValueError(f"x_view must be 'gen' or 'lm', got '{x_view}'")
    if y_stat not in Y_STAT_KEY:
        raise ValueError(f"y_stat must be one of {list(Y_STAT_KEY)}, got '{y_stat}'")
    # Flip the y-axis for variance so up = more robust, unless overridden.
    invert_y: bool = cfg.get("invert_y", y_stat == "clv")

    # Cross-template metrics only exist for majority-mode runs, so this is not read from
    # cfg.template_mode (which defaults to "all" in experiments.yaml).
    template_mode = "majority"
    x_metric_key = f"{'hidden_sim_margin' if x_kind == 'margin' else 'js_div'}_{x_view}"
    x_label = f"{X_METRIC_LABELS[x_kind]} ({x_view}, {x_split})"
    y_stat_key = Y_STAT_KEY[y_stat]
    y_label = f"{Y_STAT_LABELS[y_stat]} ({y_split})"
    outlier_method = OUTLIER_METHOD[x_kind]
    residual_label = RESIDUAL_LABEL[x_kind]
    # The residual drop-line wording is accuracy-specific, so only annotate it for the avg y-axis.
    show_residual = x_view == "gen" and y_stat == "avg"

    model_data: dict[str, list[dict]] = {}
    methods_seen: set[str] = set()
    for model_name in model_names:
        print(f"\n{'=' * 60}\nModel: {model_name}\n{'=' * 60}")
        run_specs = [f"{model_name}_{m}" for m in methods]
        build_args = {"model_name": model_name, "overwrite": overwrite, "template_mode": template_mode}
        y_runs = load_runs(run_specs, {**build_args, "split": y_split})
        x_runs = y_runs if x_split == y_split else load_runs(run_specs, {**build_args, "split": x_split})

        entries: list[dict] = []
        for m in methods:
            run_name = f"{model_name}_{m}"
            if run_name not in y_runs or run_name not in x_runs:
                continue
            _, y_summary = y_runs[run_name]
            _, x_summary = x_runs[run_name]
            x_val = x_summary["overall"].get(x_metric_key, {}).get("avg")
            y_val = y_summary["overall"].get(ACC_METRIC, {}).get(y_stat_key)
            if x_val is None or y_val is None:
                warnings.warn(f"Run '{run_name}' missing {x_metric_key}/{ACC_METRIC}.{y_stat_key}, skipping point.")
                continue
            entries.append({"method": m, "x": x_val, "y": y_val})
            methods_seen.add(m)

        if len(entries) >= 2:
            model_data[model_name] = entries
        else:
            warnings.warn(f"Fewer than 2 usable runs for model '{model_name}', skipping panel.")

    if not model_data:
        warnings.warn("No model data found, nothing to plot.")
        return

    methods_present = [m for m in methods if m in methods_seen]
    y_name = "rougeL" if y_stat == "avg" else f"rougeL_{y_stat}"
    out = resolve_plot_path(output, f"{x_metric_key}_x{x_split}_vs_{y_name}_{y_split}.pdf")
    plot_grid(model_data, out, x_label, y_label, outlier_method, residual_label, show_residual, invert_y, methods_present)


if __name__ == "__main__":
    sys.exit(main())
