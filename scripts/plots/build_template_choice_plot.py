"""
Single-template choice plot.

Part 2 of the "impact of the number of training templates" story: at a *fixed* count
of one template, does it matter *which* template you train on? The answer is no — the
single-template runs cluster tightly regardless of how the template is chosen (fixed
`single_0/1/2`, a random pick `single_random`, or the empirically best/worst template
`single_best`/`single_worst`), while `all_shuffled` sits well above all of them. The
selection lottery is not a usable lever; only adding templates moves robustness.

The figure mirrors the per-method delta dot plot of `build_robustness_grid_plot.py`: one row per
single-template run, with the avg (circle), best-template (square) and worst-template
(triangle) Rouge-L expressed as a delta against the `single_0` baseline (the first
template, at delta 0). The rows use a fixed order shared across model panels so the
choices line up, and `all_shuffled` is drawn as vertical reference lines (avg/best/worst)
to make the gap between "any single template" and "all templates" the dominant visual.

Reads model names and settings from cfgs/template_num_experiments.yaml.

Usage:
    python scripts/plots/build_template_choice_plot.py --config cfgs/template_num_experiments.yaml
    python scripts/plots/build_template_choice_plot.py \\
        --config cfgs/template_num_experiments.yaml split=val template_mode=majority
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

from scripts.plots.build_robustness_grid_plot import (
    ALPHA_BAR,
    COLORS,
    MARKER_SIZE,
    REF_LW_COL,
    SPAN_LW,
    STAR_FONT,
)
from scripts.plots.labels import METHOD_LABELS, METRIC_LABELS, MODEL_LABELS
from src.eval.compare_runs import get_bootstrap_results, load_runs, resolve_plot_path

# ---------------------------------------------------------------------------
# Runs & labels
# ---------------------------------------------------------------------------

# Baseline run: its avg is the delta-0 reference (matches paper_plot's single_0 baseline).
BASELINE_RUN = "single_0"

# Single-template rows in a fixed order shared across model panels, so the choices line up.
ROW_RUNS: list[str] = ["single_random", "single_0", "single_1", "single_2", "single_best", "single_worst"]

# Drawn as vertical reference lines, not a row.
REFERENCE_RUN = "all_shuffled"

# Canonical method names (from labels.py) plus this figure's baseline/oracle hints.
CHOICE_LABELS: dict[str, str] = {
    "single_random": METHOD_LABELS["single_random"],
    "single_0": f"{METHOD_LABELS['single_0']} (baseline)",
    "single_1": METHOD_LABELS["single_1"],
    "single_2": METHOD_LABELS["single_2"],
    "single_best": f"{METHOD_LABELS['single_best']} (oracle)",
    "single_worst": f"{METHOD_LABELS['single_worst']} (oracle)",
}

REF_COLOR = "#7E57C2"  # all_shuffled reference (distinct from the avg/best/worst marker hues)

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

_CI_STATS = {"avg", "best_template", "worst_template"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _build_model_entry(
    model_name: str,
    experiment_name: str,
    split: str,
    template_mode: str,
    runs: dict,
    metric: str,
    calculate_ci: bool,
    overwrite_significance: bool,
) -> Optional[dict]:
    """Per-run avg/best/worst plus the all_shuffled reference, in the fixed ROW_RUNS order.

    Significance groups are computed over the single-template runs only --- ``all_shuffled`` is shown
    as a reference line but excluded from the bootstrap ranking, so a star marks the best *single
    template* rather than agreement with the all-templates run that dominates every choice.
    """
    stats = ["avg", "best_template", "worst_template"]
    reference_run = f"{model_name}_{REFERENCE_RUN}"
    rows, merged_scores_list = [], []
    for run_name, (run_scores, summary) in runs.items():
        if run_name == reference_run:
            continue  # reference only; kept out of the significance pool
        merged_scores_list.append(run_scores)
        s = summary["overall"][metric]
        rows.append({"run": run_name, **{f"{metric}_{stat}": _stat_value(s, stat) for stat in stats}})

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

    def entry(method: str) -> Optional[dict]:
        run_name = f"{model_name}_{method}"
        if run_name not in summary_df.index:
            return None
        s = summary_df.loc[run_name]
        return {
            "label": CHOICE_LABELS.get(method, method),
            "avg": s[f"{metric}_avg"],
            "best": s[f"{metric}_best_template"],
            "worst": s[f"{metric}_worst_template"],
            "sig_avg": run_name in best_groups.get("avg", set()),
            "sig_best": run_name in best_groups.get("best_template", set()),
            "sig_worst": run_name in best_groups.get("worst_template", set()),
        }

    def reference_entry() -> Optional[dict]:
        # all_shuffled is excluded from summary_df, so read its stats straight from the run summary.
        if reference_run not in runs:
            return None
        s = runs[reference_run][1]["overall"][metric]
        return {
            stat_key: _stat_value(s, stat)
            for stat_key, stat in (("avg", "avg"), ("best", "best_template"), ("worst", "worst_template"))
        }

    baseline = entry(BASELINE_RUN)
    if baseline is None:
        warnings.warn(f"Baseline run '{model_name}_{BASELINE_RUN}' not found, skipping model.")
        return None

    return {
        "baseline": baseline,
        "rows": [e for m in ROW_RUNS if (e := entry(m)) is not None],
        "reference": reference_entry(),
    }


def _stat_value(stat_block: dict, stat: str) -> Optional[float]:
    """worst/best_template are nested {'score': ...}; avg is a scalar."""
    val = stat_block.get(stat)
    return val.get("score") if isinstance(val, dict) else val


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def _draw_panel(ax, model_name: str, data: dict, show_ylabel: bool, show_xlabel: bool, metric_label: str, x_lim: tuple) -> None:
    rows = data["rows"]
    n = len(rows)
    b_avg = data["baseline"]["avg"]

    x_min, x_max = x_lim
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.5, n - 0.5)
    ax.invert_yaxis()

    # Reference lines: the all_shuffled target (avg/best/worst).
    ref = data.get("reference")
    if ref is not None:
        for stat in ("avg", "best", "worst"):
            ax.axvline(ref[stat] - b_avg, color=REF_COLOR, lw=REF_LW_COL, alpha=0.7, ls=(0, (1, 1.5)), zorder=1)

    for i, run in enumerate(rows):
        d_avg, d_best, d_worst = run["avg"] - b_avg, run["best"] - b_avg, run["worst"] - b_avg
        is_baseline = run["label"] == data["baseline"]["label"]

        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="black", alpha=0.025, zorder=0)

        if not is_baseline:
            bar_color = COLORS["bar_pos"] if d_avg >= 0 else COLORS["bar_neg"]
            ax.barh(i, d_avg, left=0, height=0.22, color=bar_color, alpha=ALPHA_BAR, zorder=2)

        ax.plot([d_worst, d_best], [i, i], color="black", alpha=0.18, lw=SPAN_LW, linestyle=(0, (3, 2)), zorder=3)
        for x_end in (d_worst, d_best):
            ax.plot([x_end, x_end], [i - 0.12, i + 0.12], color="gray", lw=1.0, zorder=3)

        ms = MARKER_SIZE
        ax.scatter(d_worst, i, marker="v", s=ms**2, color=COLORS["worst"], zorder=4, linewidths=0)
        ax.scatter(d_best, i, marker="s", s=ms**2, color=COLORS["best"], zorder=4, linewidths=0)
        ax.scatter(d_avg, i, marker="o", s=ms**2, color=COLORS["avg"], zorder=5, linewidths=0)

        if not is_baseline:
            xoff = 0.008 if d_avg >= 0 else -0.008
            ha = "left" if d_avg >= 0 else "right"
            ax.text(d_avg + xoff, i, f"{d_avg * 100:+.1f}", va="center", ha=ha, fontsize=12, color="#555555", zorder=6)

        star_kw = dict(va="bottom", ha="center", fontsize=12, color=COLORS["star"], zorder=6, fontproperties=STAR_FONT)
        for flag, x_pos in (("sig_avg", d_avg), ("sig_best", d_best), ("sig_worst", d_worst)):
            if run.get(flag):
                ax.text(x_pos, i - 0.10, "★", **star_kw)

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


def _legend_handles(show_sig: bool) -> list:
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["avg"], markersize=6, label="avg"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=COLORS["best"], markersize=6, label="best template"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor=COLORS["worst"], markersize=6, label="worst template"),
        Line2D(
            [0],
            [0],
            color=REF_COLOR,
            lw=REF_LW_COL,
            ls=(0, (1, 1.5)),
            label=f"{METHOD_LABELS['all_shuffled']} (avg/best/worst)",
        ),
    ]
    if show_sig:
        handles.append(
            Line2D([0], [0], marker="*", color=COLORS["star"], markersize=9, linestyle="None", label="stat. best in metric")
        )
    return handles


def _compute_x_lim(model_data: dict, label_pad: float = 0.04, margin: float = 0.015) -> tuple:
    """Tight x limits from the actual deltas across all panels, including the all_shuffled reference."""
    lo, hi = 0.0, 0.0
    for data in model_data.values():
        b_avg = data["baseline"]["avg"]
        runs = list(data["rows"])
        if data.get("reference") is not None:
            runs.append(data["reference"])
        for run in runs:
            lo = min(lo, run["worst"] - b_avg)
            hi = max(hi, run["best"] - b_avg, run["avg"] - b_avg + label_pad)
    return lo - margin, hi + margin


def plot_template_choice(model_data: dict, output_path: str, metric_label: str, show_sig: bool) -> None:
    """Render all models side by side, sharing the row order and a single legend."""
    items = list(model_data.items())
    max_n = max(len(d["rows"]) for _, d in items)
    panel_h = 0.40 * max_n + 0.8
    x_lim = _compute_x_lim(model_data)

    fig, axes = plt.subplots(1, len(items), figsize=(7.5 * len(items), panel_h + 0.6), squeeze=False)

    for idx, (model_name, data) in enumerate(items):
        _draw_panel(
            axes[0][idx], model_name, data, show_ylabel=(idx == 0), show_xlabel=True, metric_label=metric_label, x_lim=x_lim
        )

    fig.legend(
        handles=_legend_handles(show_sig), fontsize=18, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=5, frameon=False
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@config.parse
def main(cfg: DictConfig) -> None:
    experiment_name: str = cfg.get("experiment_name", "template_num")
    model_names: list[str] = list(cfg.model_names)
    overwrite: bool = cfg.get("overwrite", False)
    metric: str = cfg.get("metric", "rougeL")
    split: str = cfg.get("split", "test")
    template_mode: str = cfg.get("template_mode", "all")
    calculate_ci: bool = cfg.get("calculate_ci", True)
    overwrite_significance: bool = cfg.get("overwrite_significance", False)
    output: Optional[str] = cfg.get("output", None)

    metric_label = METRIC_LABELS.get(metric, metric)
    choice_methods = list(dict.fromkeys([BASELINE_RUN, *ROW_RUNS, REFERENCE_RUN]))

    model_data: dict = {}
    for model_name in model_names:
        print(f"\n{'=' * 60}\nModel: {model_name}\n{'=' * 60}")
        run_specs = [f"{model_name}_{m}" for m in choice_methods]
        runs = load_runs(
            run_specs,
            {
                "model_name": model_name,
                "split": split,
                "overwrite": overwrite,
                "template_mode": template_mode,
            },
        )
        entry = _build_model_entry(
            model_name, experiment_name, split, template_mode, runs, metric, calculate_ci, overwrite_significance
        )
        if entry is not None:
            model_data[model_name] = entry

    if not model_data:
        warnings.warn("No model data found, nothing to plot.")
        return

    suffix = f"_{experiment_name}_{template_mode}_{split}_{metric}"
    out = resolve_plot_path(output, f"template_choice{suffix}.pdf")
    plot_template_choice(model_data, out, metric_label, show_sig=calculate_ci)


if __name__ == "__main__":
    sys.exit(main())
