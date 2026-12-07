"""
Accuracy–robustness frontier plot.

Scatter of average accuracy (x) vs conditional local variance (y, axis flipped so
that *up = more robust*). One point per run, colored by method, with the
Pareto-optimal set connected by a line. Faceted 2×2 by model.

This single figure carries §5.2: it visually places `one_at_a_time` *inside* the
frontier while `all_shuffled` and `ties`/`dare_ties` sit on it. Use `rougeL` for
the main figure; `rank_acc` (which saturates) goes to the appendix.

Stars mark the bootstrap "statistically-best" group (shared with compare_runs): a pink
star above a point for robustness (conditional local variance), an indigo star to its
right for accuracy (avg). Disable with calculate_ci=false.

Reads model names, methods, and settings from cfgs/main_experiments.yaml. Figure labels follow
the paper's naming conventions via scripts/plots/labels.py (rendered forms of the LaTeX macros,
since this env has no LaTeX).

Usage:
    python -m scripts.plots.build_frontier_plot --config cfgs/main_experiments.yaml metric=rougeL
    python -m scripts.plots.build_frontier_plot --config cfgs/main_experiments.yaml metric=rank_acc  # appendix
    python -m scripts.plots.build_frontier_plot --config cfgs/main_experiments.yaml split=val template_mode=majority
"""

from __future__ import annotations

import math
import sys
import warnings
from typing import Optional

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from omegaconf import DictConfig
from torchtune import config

# Canonical, paper-consistent names (rendered forms of the LaTeX macros; no LaTeX in this env).
from scripts.plots.labels import CLV_LABEL, METHOD_LABELS, METHOD_SHORT, METRIC_LABELS, MODEL_LABELS
from src.eval.compare_runs import CORRECTNESS_THRESHOLD, get_bootstrap_results, load_runs, resolve_plot_path

# ---------------------------------------------------------------------------
# Labels & colors
# ---------------------------------------------------------------------------

# Baselines in grays, robustness methods in saturated hues so the frontier reads clearly.
METHOD_COLORS: dict[str, str] = {
    "single_0": "#9E9E9E",
    "single_1": "#6D6D6D",
    "single_2": "#C2C2C2",
    "all_shuffled": "#378ADD",
    "all_in_one_batch": "#7E57C2",
    "one_at_a_time": "#D85A30",
    "ppcl": "#E0A116",
    "coin": "#00897B",
    "coin_gen": "#AD1457",
    "ties": "#639922",
    "dare_ties": "#2E7D32",
}

FRONTIER_COLOR = "#333333"
ROBUST_STAR_COLOR = "#D81B60"  # robustness significance (star above the point)
ACC_STAR_COLOR = "#283593"  # accuracy significance (star to the right of the point)
STAR_FONT = FontProperties(family="DejaVu Sans")
MARKER_SIZE = 9
ANNOT_FONTSIZE = 8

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
# Pareto frontier
# ---------------------------------------------------------------------------


def _pareto_indices(avgs: list[float], clvs: list[float]) -> set[int]:
    """Indices of the non-dominated points: maximize avg, minimize conditional local variance.

    Point i is dominated when some j is at least as good on both axes and strictly better on one.
    """
    n = len(avgs)
    keep: set[int] = set()
    for i in range(n):
        dominated = any(
            (avgs[j] >= avgs[i] and clvs[j] <= clvs[i]) and (avgs[j] > avgs[i] or clvs[j] < clvs[i]) for j in range(n) if j != i
        )
        if not dominated:
            keep.add(i)
    return keep


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------


def _significance_groups(
    experiment_name: str,
    split: str,
    template_mode: str,
    metric: str,
    runs: dict,
    calculate_ci: bool,
    overwrite_significance: bool,
) -> tuple[set[str], set[str]]:
    """Bootstrap "statistically best" groups for accuracy (avg, higher better) and robustness
    (conditional_local_variance, lower better).

    Builds the same summary_df/merged_scores over the full run set that compare_runs.build_table uses,
    so the disk-cached significance (keyed on a content hash) is shared and loads instantly.
    """
    if not calculate_ci or len(runs) < 2:
        return set(), set()

    rows, merged = [], []
    for run_name, (run_scores, summary) in runs.items():
        merged.append(run_scores)
        s = summary["overall"].get(metric, {})
        rows.append(
            {
                "run": run_name,
                f"{metric}_avg": s.get("avg"),
                f"{metric}_conditional_local_variance": s.get("conditional_local_variance"),
            }
        )
    summary_df = pd.DataFrame(rows).set_index("run")
    merged_scores = pd.concat(merged, ignore_index=True)

    avg_group = get_bootstrap_results(
        experiment_name,
        split,
        template_mode,
        "avg",
        metric,
        summary_df,
        merged_scores,
        higher_is_better=True,
        overwrite_significance=overwrite_significance,
    )
    clv_group = get_bootstrap_results(
        experiment_name,
        split,
        template_mode,
        "conditional_local_variance",
        metric,
        summary_df,
        merged_scores,
        higher_is_better=False,
        threshold=CORRECTNESS_THRESHOLD.get(metric, 1.0),
        overwrite_significance=overwrite_significance,
    )
    return avg_group, clv_group


# ---------------------------------------------------------------------------
# Core drawing
# ---------------------------------------------------------------------------


def _draw_panel(
    ax,
    model_name: str,
    entries: list[dict],
    show_xlabel: bool,
    show_ylabel: bool,
    metric_label: str,
) -> None:
    avgs = [e["avg"] for e in entries]
    clvs = [e["clv"] for e in entries]
    front = _pareto_indices(avgs, clvs)

    # Pareto frontier line (sort by avg so the connection follows the trade-off curve).
    front_sorted = sorted(front, key=lambda i: avgs[i])
    if len(front_sorted) >= 2:
        ax.plot(
            [avgs[i] for i in front_sorted],
            [clvs[i] for i in front_sorted],
            color=FRONTIER_COLOR,
            lw=1.6,
            alpha=0.9,
            zorder=2,
            solid_capstyle="round",
        )

    obstacles = []  # star annotations the label placer must steer clear of
    pending = []  # (x, y, short_tag) annotations placed after layout to avoid overlaps
    for i, e in enumerate(entries):
        on_front = i in front
        ax.scatter(
            avgs[i],
            clvs[i],
            s=MARKER_SIZE**2,
            color=METHOD_COLORS.get(e["method"], "#888888"),
            edgecolors="black" if on_front else "none",
            linewidths=1.3 if on_front else 0,
            zorder=5 if on_front else 4,
        )
        pending.append((avgs[i], clvs[i], METHOD_SHORT.get(e["method"], e["method"])))

        # Stars mark the statistically-best group: a pink star above the point for robustness (the
        # "up = more robust" direction), an indigo star to its right for accuracy (higher = better on x).
        # fontsize chosen so the rendered glyph matches the legend's markersize=11 star marker.
        star_kw = dict(ha="center", va="center", fontsize=16, fontproperties=STAR_FONT, zorder=7)
        if e.get("sig_clv"):
            obstacles.append(
                ax.annotate(
                    "★", (avgs[i], clvs[i]), textcoords="offset points", xytext=(0, 12), color=ROBUST_STAR_COLOR, **star_kw
                )
            )
        if e.get("sig_avg"):
            obstacles.append(
                ax.annotate(
                    "★", (avgs[i], clvs[i]), textcoords="offset points", xytext=(13, -2), color=ACC_STAR_COLOR, **star_kw
                )
            )

    # Stash for the post-layout label placer (see _place_panel_labels).
    ax._pending_labels = pending
    ax._label_obstacles = obstacles

    # Limits with a small symmetric margin; labels fan out in all directions so the old
    # oversized right pad is no longer needed (keeps the data filling the panel).
    x_lo, x_hi = min(avgs), max(avgs)
    y_lo, y_hi = min(clvs), max(clvs)
    x_pad = (x_hi - x_lo) * 0.14 + 1e-3
    y_pad = (y_hi - y_lo) * 0.20 + 1e-4
    ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
    ax.invert_yaxis()  # low variance (more robust) ends up at the top

    if show_xlabel:
        ax.set_xlabel(f"Avg {metric_label}", fontsize=13)
    if show_ylabel:
        ax.set_ylabel(f"{CLV_LABEL}  (↑ more robust)", fontsize=13)
    ax.xaxis.set_tick_params(length=3)
    ax.yaxis.set_tick_params(length=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="black", alpha=0.06, linewidth=0.8, zorder=0)
    ax.set_title(MODEL_LABELS.get(model_name, model_name), fontsize=15)


def _place_panel_labels(ax, renderer) -> None:
    """Place the short method tags after layout, greedily steering each label to the first
    candidate direction whose text box clears the markers, stars, and already-placed labels.

    Without a label-repel library (no adjustText here), this is the pragmatic fix for the
    overlap the user hit on tight clusters: each label tries 8 offsets (up-right first, then
    around the clock); if every direction is blocked it falls back to up-right with a thin
    leader line so the tag stays readable. Needs a renderer to measure text extents.
    """
    pending = getattr(ax, "_pending_labels", [])
    if not pending:
        return
    if renderer is None:  # no renderer (unexpected backend) -> simple fixed offset, no measuring
        for x, y, text in pending:
            ax.annotate(
                text, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=ANNOT_FONTSIZE, color="#333333", zorder=6
            )
        return

    fig = ax.figure
    placed: list[Bbox] = []
    # Seed obstacles with the markers (so labels don't sit on points) and the significance stars.
    r_px = MARKER_SIZE * fig.dpi / 72.0 * 0.6
    for x, y, _ in pending:
        px, py = ax.transData.transform((x, y))
        placed.append(Bbox.from_bounds(px - r_px, py - r_px, 2 * r_px, 2 * r_px))
    for art in getattr(ax, "_label_obstacles", []):
        try:
            placed.append(art.get_window_extent(renderer))
        except Exception:
            pass

    stroke = [pe.withStroke(linewidth=1.6, foreground="white")]  # keep tags legible over lines/grid
    candidates = [(6, 5), (7, -9), (-7, 5), (-9, -9), (12, -1), (-14, -1), (1, 12), (2, -14)]
    for x, y, text in pending:
        chosen = None
        for ox, oy in candidates:
            ann = ax.annotate(
                text,
                (x, y),
                textcoords="offset points",
                xytext=(ox, oy),
                fontsize=ANNOT_FONTSIZE,
                color="#333333",
                zorder=6,
                ha="left" if ox >= 0 else "right",
                va="bottom" if oy >= 0 else "top",
                path_effects=stroke,
            )
            bb = ann.get_window_extent(renderer)
            if not any(bb.overlaps(p) for p in placed):
                chosen = (ann, bb)
                break
            ann.remove()
        if chosen is None:  # everything blocked: keep it but draw a leader line to its point
            ox, oy = candidates[0]
            ann = ax.annotate(
                text,
                (x, y),
                textcoords="offset points",
                xytext=(ox, oy),
                fontsize=ANNOT_FONTSIZE,
                color="#333333",
                zorder=6,
                ha="left",
                va="bottom",
                path_effects=stroke,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#9a9a9a", shrinkA=0, shrinkB=1),
            )
            chosen = (ann, ann.get_window_extent(renderer))
        placed.append(chosen[1])


def _legend_handles(methods_present: list[str], show_sig: bool = True) -> list:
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
    handles.append(Line2D([0], [0], color=FRONTIER_COLOR, lw=1.6, label="Pareto frontier"))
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
    if show_sig:
        star = dict(marker="*", linestyle="None", markersize=11)
        handles.append(
            Line2D(
                [0],
                [0],
                markerfacecolor=ROBUST_STAR_COLOR,
                markeredgecolor=ROBUST_STAR_COLOR,
                label="★ above: best cond. local variance",
                **star,
            )
        )
        handles.append(
            Line2D(
                [0],
                [0],
                markerfacecolor=ACC_STAR_COLOR,
                markeredgecolor=ACC_STAR_COLOR,
                label="★ right: best avg Rouge-L",
                **star,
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
    annotate: bool,
    show_sig: bool = True,
) -> None:
    """Render all models in a (up to) 2-column grid with a single shared legend."""
    items = list(model_data.items())
    n = len(items)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.1 * ncols, 4.9 * nrows), squeeze=False)

    used_axes = []
    for idx, (model_name, entries) in enumerate(items):
        r, c = divmod(idx, ncols)
        _draw_panel(
            axes[r][c],
            model_name,
            entries,
            show_xlabel=(r == nrows - 1),
            show_ylabel=(c == 0),
            metric_label=metric_label,
        )
        used_axes.append(axes[r][c])

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    # Commit to a compact 3-row legend that stays within the plot width (was up to 6 wide
    # columns that spilled past the panels). ncol = ceil(handles/3) → exactly 3 rows; tight
    # spacing keeps it from forcing extra figure width.
    handles = _legend_handles(methods_present, show_sig=show_sig)
    ncol = math.ceil(len(handles) / 3)
    legend_rows = math.ceil(len(handles) / ncol)
    fig.legend(
        handles=handles,
        fontsize=12,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=ncol,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
        labelspacing=0.5,
        handlelength=1.4,
        borderaxespad=0.0,
    )
    bottom = (legend_rows * 0.26 + 0.25) / (4.9 * nrows)  # reserve just enough height for the legend
    fig.tight_layout(rect=(0, bottom, 1, 1))

    # Place the de-overlapped point labels only after layout is final, so text-extent
    # measurements use the real axes geometry (needs a drawn canvas / renderer).
    if annotate:
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
        except Exception:
            renderer = None
        for ax in used_axes:
            _place_panel_labels(ax, renderer)

    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@config.parse
def main(cfg: DictConfig) -> None:
    experiment_name: str = cfg.get("experiment_name", "default")
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    overwrite: bool = cfg.get("overwrite", False)
    metric: str = cfg.get("metric", "rougeL")
    split: str = cfg.get("split", "test")
    template_mode: str = cfg.get("template_mode", "all")
    annotate: bool = cfg.get("annotate", True)
    calculate_ci: bool = cfg.get("calculate_ci", True)
    overwrite_significance: bool = cfg.get("overwrite_significance", False)
    output: Optional[str] = cfg.get("output", None)

    metric_label = METRIC_LABELS.get(metric, metric)
    # This figure's x-axis spells out "Rouge-L" rather than the shared "ROUGE-L" label.
    xaxis_metric_label = "Rouge-L" if metric == "rougeL" else metric_label
    suffix = f"_{experiment_name}_{template_mode}_{split}_{metric}"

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

        avg_group, clv_group = _significance_groups(
            experiment_name, split, template_mode, metric, runs, calculate_ci, overwrite_significance
        )

        entries: list[dict] = []
        for m in methods:
            run_name = f"{model_name}_{m}"
            if run_name not in runs:
                continue
            _, summary = runs[run_name]
            s = summary["overall"].get(metric)
            if not s:
                continue
            avg = s.get("avg")
            clv = s.get("conditional_local_variance")
            if avg is None or clv is None:
                warnings.warn(f"Run '{run_name}' missing avg/conditional_local_variance for {metric}, skipping point.")
                continue
            entries.append(
                {
                    "method": m,
                    "label": METHOD_LABELS.get(m, m),
                    "avg": avg,
                    "clv": clv,
                    "sig_avg": run_name in avg_group,
                    "sig_clv": run_name in clv_group,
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
    out = resolve_plot_path(output, f"frontier{suffix}.pdf")
    plot_grid(model_data, out, xaxis_metric_label, methods_present, annotate, show_sig=calculate_ci)


if __name__ == "__main__":
    sys.exit(main())
