"""
Prompt robustness delta dot plot generator.
Produces a single PDF with all models in a 2×2 grid and one shared legend.

Usage:
    python build_paper_plot.py

Add new models by extending MODEL_DATA below.
Significance flags (sig_avg, sig_best, sig_worst) mark membership in the
statistically best group per metric under pairwise bootstrapped testing.
"""

from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

STAR_FONT = FontProperties(family="DejaVu Sans")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# Each model entry:
#   "baseline": the single-template run, used as the zero reference
#   "methods":  list of other runs, ordered top-to-bottom in the plot
#
# Each run dict keys:
#   label       display name (str)
#   avg         mean em across templates (float)
#   best        best-template em (float)
#   worst       worst-template em (float)
#   sig_avg     in statistically best group for avg   (bool)
#   sig_best    in statistically best group for best  (bool)
#   sig_worst   in statistically best group for worst (bool)

MODEL_DATA = {
    "Qwen-1B": {
        "baseline": {
            "label": "single template (baseline)",
            "avg": 0.4218,
            "best": 0.5705,
            "worst": 0.1269,
            "sig_avg": False,
            "sig_best": False,
            "sig_worst": False,
        },
        "methods": [
            {
                "label": "PPCL",
                "avg": 0.4762,
                "best": 0.5872,
                "worst": 0.3121,
                "sig_avg": True,
                "sig_best": False,
                "sig_worst": True,
            },
            {
                "label": "All templates randomly",
                "avg": 0.4722,
                "best": 0.6015,
                "worst": 0.2052,
                "sig_avg": True,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "All majority templates randomly",
                "avg": 0.4643,
                "best": 0.5842,
                "worst": 0.2137,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "ALL templates per batch",
                "avg": 0.4624,
                "best": 0.5918,
                "worst": 0.2334,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "One template per batch",
                "avg": 0.4604,
                "best": 0.6075,
                "worst": 0.2283,
                "sig_avg": False,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "CoIN",
                "avg": 0.4569,
                "best": 0.5716,
                "worst": 0.2736,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
        ],
    },
    "Fake-Qwen-8B": {
        "baseline": {
            "label": "single template (baseline)",
            "avg": 0.4218,
            "best": 0.5705,
            "worst": 0.1269,
            "sig_avg": False,
            "sig_best": False,
            "sig_worst": False,
        },
        "methods": [
            {
                "label": "PPCL",
                "avg": 0.4762,
                "best": 0.5872,
                "worst": 0.3121,
                "sig_avg": True,
                "sig_best": False,
                "sig_worst": True,
            },
            {
                "label": "All templates randomly",
                "avg": 0.4722,
                "best": 0.6015,
                "worst": 0.2052,
                "sig_avg": True,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "All majority templates randomly",
                "avg": 0.4643,
                "best": 0.5842,
                "worst": 0.2137,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "ALL templates per batch",
                "avg": 0.4624,
                "best": 0.5918,
                "worst": 0.2334,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "One template per batch",
                "avg": 0.4604,
                "best": 0.6075,
                "worst": 0.2283,
                "sig_avg": False,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "CoIN",
                "avg": 0.4569,
                "best": 0.5716,
                "worst": 0.2736,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
        ],
    },
    "Fake-Llama-1B": {
        "baseline": {
            "label": "single template (baseline)",
            "avg": 0.4218,
            "best": 0.5705,
            "worst": 0.1269,
            "sig_avg": False,
            "sig_best": False,
            "sig_worst": False,
        },
        "methods": [
            {
                "label": "PPCL",
                "avg": 0.4762,
                "best": 0.5872,
                "worst": 0.3121,
                "sig_avg": True,
                "sig_best": False,
                "sig_worst": True,
            },
            {
                "label": "All templates randomly",
                "avg": 0.4722,
                "best": 0.6015,
                "worst": 0.2052,
                "sig_avg": True,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "All majority templates randomly",
                "avg": 0.4643,
                "best": 0.5842,
                "worst": 0.2137,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "ALL templates per batch",
                "avg": 0.4624,
                "best": 0.5918,
                "worst": 0.2334,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "One template per batch",
                "avg": 0.4604,
                "best": 0.6075,
                "worst": 0.2283,
                "sig_avg": False,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "CoIN",
                "avg": 0.4569,
                "best": 0.5716,
                "worst": 0.2736,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
        ],
    },
    "Fake-Llama-8B": {
        "baseline": {
            "label": "single template (baseline)",
            "avg": 0.4218,
            "best": 0.5705,
            "worst": 0.1269,
            "sig_avg": False,
            "sig_best": False,
            "sig_worst": False,
        },
        "methods": [
            {
                "label": "PPCL",
                "avg": 0.4762,
                "best": 0.5872,
                "worst": 0.3121,
                "sig_avg": True,
                "sig_best": False,
                "sig_worst": True,
            },
            {
                "label": "All templates randomly",
                "avg": 0.4722,
                "best": 0.6015,
                "worst": 0.2052,
                "sig_avg": True,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "All majority templates randomly",
                "avg": 0.4643,
                "best": 0.5842,
                "worst": 0.2137,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "ALL templates per batch",
                "avg": 0.4624,
                "best": 0.5918,
                "worst": 0.2334,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
            {
                "label": "One template per batch",
                "avg": 0.4604,
                "best": 0.6075,
                "worst": 0.2283,
                "sig_avg": False,
                "sig_best": True,
                "sig_worst": False,
            },
            {
                "label": "CoIN",
                "avg": 0.4569,
                "best": 0.5716,
                "worst": 0.2736,
                "sig_avg": False,
                "sig_best": False,
                "sig_worst": False,
            },
        ],
    },
}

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
        "font.size": 9,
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


def _draw_panel(ax, model_name: str, data: dict, show_ylabel: bool, show_xlabel: bool) -> None:
    baseline = data["baseline"]
    methods = data["methods"]
    rows = methods + [baseline]
    n = len(rows)

    b_avg = baseline["avg"]
    b_best = baseline["best"]
    b_worst = baseline["worst"]

    def deltas(run):
        return run["avg"] - b_avg, run["best"] - b_avg, run["worst"] - b_avg

    x_min, x_max = -0.32, 0.22
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.5, n - 0.5)
    ax.invert_yaxis()

    ref_kw = dict(linestyle="--", zorder=1)
    ax.axvline(0, color=COLORS["avg"], lw=REF_LW_AVG, alpha=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.axvline(b_best - b_avg, color=COLORS["best"], lw=REF_LW_COL, alpha=ALPHA_LINE, **ref_kw)
    ax.axvline(b_worst - b_avg, color=COLORS["worst"], lw=REF_LW_COL, alpha=ALPHA_LINE, **ref_kw)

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
            ax.text(d_avg + xoff, i, lbl, va="center", ha=ha, fontsize=7.5, color="#555555", zorder=6)

        star_kw = dict(va="bottom", ha="center", fontsize=8, color=COLORS["star"], zorder=6, fontproperties=STAR_FONT)
        star_yoff = i - 0.10
        if run.get("sig_avg"):
            ax.text(d_avg, star_yoff, "★", **star_kw)
        if run.get("sig_best"):
            ax.text(d_best, star_yoff, "★", **star_kw)
        if run.get("sig_worst"):
            ax.text(d_worst, star_yoff, "★", **star_kw)

    ax.set_yticks(range(n))
    ax.set_yticklabels([r["label"] for r in rows] if show_ylabel else [""] * n, fontsize=8.5)

    x_ticks = np.arange(-0.30, 0.25, 0.10)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([("0" if t == 0 else f"{t * 100:+.0f}") for t in x_ticks], fontsize=8)
    if show_xlabel:
        ax.set_xlabel("Δ em (pp)", fontsize=8.5)
    ax.xaxis.set_tick_params(length=3)
    ax.yaxis.set_tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="black", alpha=0.06, linewidth=0.8, zorder=0)
    ax.set_title(model_name, fontsize=10, fontweight="normal")


def _legend_handles() -> list:
    return [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["avg"], markersize=6, label="avg"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=COLORS["best"], markersize=6, label="best template"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor=COLORS["worst"], markersize=6, label="worst template"),
        Line2D([0], [0], marker="*", color=COLORS["star"], markersize=9, linestyle="None", label="stat. best in metric"),
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plot_grid(model_data: dict, output_path: str = "robustness_grid.pdf") -> None:
    """Render all models in a 2×2 grid with a single shared legend."""
    items = list(model_data.items())
    max_n = max(len(d["methods"]) + 1 for _, d in items)
    panel_h = 0.55 * max_n + 0.8

    fig, axes = plt.subplots(2, 2, figsize=(12, 2 * panel_h + 0.7))

    for idx, (model_name, data) in enumerate(items):
        row, col = divmod(idx, 2)
        _draw_panel(axes[row, col], model_name, data, show_ylabel=(col == 0), show_xlabel=(row == 1))

    fig.legend(handles=_legend_handles(), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {output_path}")
    plt.close(fig)


def plot_model(model_name: str, data: dict, output_path: Optional[str] = None) -> None:
    """Render a single model panel (standalone use)."""
    n = len(data["methods"]) + 1
    fig_h = 0.55 * n + 1.0
    fig, ax = plt.subplots(figsize=(7, fig_h))

    _draw_panel(ax, model_name, data, show_ylabel=True, show_xlabel=True)
    ax.legend(handles=_legend_handles(), fontsize=7.5, loc="upper left", frameon=False)

    fig.tight_layout()
    path = output_path or f"{model_name}_robustness.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=300)
    print(f"Saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    plot_grid(MODEL_DATA)
