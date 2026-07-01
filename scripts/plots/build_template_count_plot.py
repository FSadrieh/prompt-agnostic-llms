"""
Template-count dose-response plot.

Part 1 of the "impact of the number of training templates" story: how do average
performance, worst-template performance, and conditional local variance move as we
increase the *number* of training templates?

X is the number of training templates per dataset (real mean counts, not ordinal):
the single-template runs sit at 1, the staged `all_shuffled_*_templates` runs at 2/3,
`all_shuffled` (majority templates) at its mean majority count, and
`all_shuffled_non_majority` (all templates) at its mean filtered count. The
single-template run (`single_random`) sits at x=1.

Y stacks three panels — avg (↑ better), worst-template (↑ better) and conditional
local variance (↑ more robust) — with one line per model. Every panel is oriented so
that *up = better*: the variance panel keeps its raw (positive) values but has its
y-axis flipped, so lower variance sits at the top. The trend is monotone but
diminishing: most of the gain is already realized by the majority set, and the last
(non-majority) templates add little.

Reads model names and settings from cfgs/template_num_experiments.yaml. The mean
template counts for the `majority`/`all` x-positions come from the dataset metadata
and are configurable via `majority_template_count` / `all_template_count`.

Usage:
    python scripts/plots/build_template_count_plot.py --config cfgs/template_num_experiments.yaml
    python scripts/plots/build_template_count_plot.py \\
        --config cfgs/template_num_experiments.yaml split=val template_mode=majority
    python scripts/plots/build_template_count_plot.py \\
        --config cfgs/template_num_experiments.yaml side_by_side=true
"""

from __future__ import annotations

import sys
import warnings
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from torchtune import config

from scripts.plots.labels import METRIC_LABELS, MODEL_LABELS
from src.eval.compare_runs import load_runs, resolve_plot_path

# ---------------------------------------------------------------------------
# Template-count ladder
# ---------------------------------------------------------------------------

# Runs whose x-position is a fixed integer template count.
LADDER_COUNTS: dict[str, int] = {
    "all_shuffled_2_templates": 2,
    "all_shuffled_3_templates": 3,
}

# Runs whose x-position is a mean template count read from the dataset metadata
# (filled in from the config at runtime).
MAJORITY_RUN = "all_shuffled"
ALL_RUN = "all_shuffled_non_majority"

# Single-template run reported at x=1.
SINGLE_RUN = "single_random"

# Per-model styling: one colored line each.
MODEL_COLORS: dict[str, str] = {
    "Llama-1B": "#D85A30",
    "Qwen-1B": "#378ADD",
    "Llama-8B": "#B23A48",
    "Qwen-8B": "#1F5FA8",
}

# (stat key in summary["overall"][metric], panel label, lower_is_better)
# lower_is_better panels keep their raw positive values but flip the y-axis, so every
# panel reads the same way: up = better.
PANELS: list[tuple[str, str, bool]] = [
    ("avg", "Avg {metric}\n(↑ better)", False),
    ("worst_template", "Worst tmpl. {metric}\n(↑ better)", False),
    ("conditional_local_variance", "Cond. local var.\n(↑ more robust)", True),
]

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
# Data extraction
# ---------------------------------------------------------------------------


def _stat(summary: dict, metric: str, key: str) -> Optional[float]:
    """Pull one overall statistic; worst/best_template are nested dicts with a 'score'."""
    s = summary["overall"].get(metric)
    if not s:
        return None
    val = s.get(key)
    if isinstance(val, dict):  # worst_template / best_template
        return val.get("score")
    return val


def _ladder_points(
    runs: dict,
    model_name: str,
    metric: str,
    key: str,
    majority_count: float,
    all_count: float,
) -> tuple[list[float], list[float]]:
    """The (x = template count, y = stat) points for the monotone ladder of one model,
    sorted by x. Single-template runs are excluded here (handled separately as a cluster)."""
    staged = dict(LADDER_COUNTS)
    staged[MAJORITY_RUN] = majority_count
    staged[ALL_RUN] = all_count

    xs, ys = [], []
    for method, x in staged.items():
        run_name = f"{model_name}_{method}"
        if run_name not in runs:
            continue
        y = _stat(runs[run_name][1], metric, key)
        if y is None:
            continue
        xs.append(float(x))
        ys.append(float(y))

    order = sorted(range(len(xs)), key=lambda i: xs[i])
    return [xs[i] for i in order], [ys[i] for i in order]


def _single_point(runs: dict, model_name: str, metric: str, key: str) -> Optional[float]:
    """Score of the single-template run (`single_random`) at x=1."""
    run_name = f"{model_name}_{SINGLE_RUN}"
    if run_name not in runs:
        return None
    y = _stat(runs[run_name][1], metric, key)
    return float(y) if y is not None else None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def _draw_panel(
    ax,
    model_runs: dict,
    key: str,
    ylabel: str,
    metric: str,
    metric_label: str,
    majority_count: float,
    all_count: float,
    lower_is_better: bool = False,
) -> None:
    for model_name, runs in model_runs.items():
        color = MODEL_COLORS.get(model_name, "#666666")

        xs, ys = _ladder_points(runs, model_name, metric, key, majority_count, all_count)
        single = _single_point(runs, model_name, metric, key)

        # Prepend the single-template (single_random) score at x=1 so the line starts there.
        line_xs, line_ys = xs, ys
        if single is not None:
            line_xs = [1.0] + xs
            line_ys = [single] + ys

        ax.plot(line_xs, line_ys, color=color, lw=1.8, alpha=0.95, zorder=4, marker="o", markersize=5)

    ax.set_ylabel(ylabel.format(metric=metric_label), fontsize=11, labelpad=6)
    ax.xaxis.set_tick_params(length=3)
    ax.yaxis.set_tick_params(length=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="black", alpha=0.06, linewidth=0.8, zorder=0)

    # Mark the majority/all positions; the integer ladder ticks come for free.
    ticks = sorted({1, 2, 3, round(majority_count, 1), round(all_count, 1)})
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])

    # Orient every panel so up = better: flip the y-axis for lower-is-better stats
    # (conditional local variance) while keeping their raw positive values.
    if lower_is_better:
        ax.invert_yaxis()


def plot_template_count(
    model_runs: dict,
    output_path: str,
    metric: str,
    metric_label: str,
    majority_count: float,
    all_count: float,
) -> None:
    """Render the stacked dose-response panels with a single shared model legend."""
    n = len(PANELS)
    fig, axes = plt.subplots(n, 1, figsize=(6.0, 2.7 * n), sharex=True, squeeze=False)

    for i, (key, ylabel, lower) in enumerate(PANELS):
        _draw_panel(axes[i][0], model_runs, key, ylabel, metric, metric_label, majority_count, all_count, lower)

    axes[-1][0].set_xlabel("Number of training templates per dataset", fontsize=12)

    handles = [
        Line2D([0], [0], color=MODEL_COLORS.get(m, "#666666"), lw=1.8, marker="o", markersize=5, label=MODEL_LABELS.get(m, m))
        for m in model_runs
    ]
    fig.legend(handles=handles, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {output_path}")
    plt.close(fig)


def plot_template_count_side_by_side(
    model_runs_list: list[dict],
    labels: list[str],
    output_path: str,
    metric: str,
    metric_label: str,
    majority_count: float,
    all_count: float,
) -> None:
    """Render two template-count plots side by side with a shared legend."""
    n = len(PANELS)
    fig, axes = plt.subplots(n, 2, figsize=(12.0, 2.7 * n), sharex=True, squeeze=False)

    for col_idx, (model_runs, label) in enumerate(zip(model_runs_list, labels)):
        for row_idx, (key, ylabel, lower) in enumerate(PANELS):
            ax = axes[row_idx, col_idx]
            _draw_panel(ax, model_runs, key, ylabel, metric, metric_label, majority_count, all_count, lower)

            if row_idx == 0:
                ax.set_title(label, fontsize=12, fontweight="bold", pad=8)

        axes[-1, col_idx].set_xlabel("Number of training templates per dataset", fontsize=11)

    handles = [
        Line2D([0], [0], color=MODEL_COLORS.get(m, "#666666"), lw=1.8, marker="o", markersize=5, label=MODEL_LABELS.get(m, m))
        for model_runs in model_runs_list
        for m in model_runs
    ]
    # Remove duplicates while preserving order
    seen = set()
    unique_handles = []
    for h in handles:
        label = h.get_label()
        if label not in seen:
            seen.add(label)
            unique_handles.append(h)

    fig.legend(handles=unique_handles, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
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
    output: Optional[str] = cfg.get("output", None)
    # Mean template counts per dataset for the staged x-positions (see dataset metadata).
    majority_count: float = float(cfg.get("majority_template_count", 5.3))
    all_count: float = float(cfg.get("all_template_count", 6.3))
    # Side-by-side plot configuration: if provided, plot val/majority and test/all together
    side_by_side: bool = cfg.get("side_by_side", False)

    metric_label = METRIC_LABELS.get(metric, metric)

    ladder_methods = list(LADDER_COUNTS) + [MAJORITY_RUN, ALL_RUN, SINGLE_RUN]

    if side_by_side:
        # Load two configurations: val/majority and test/all
        configs = [
            {"split": "val", "template_mode": "majority", "label": "Validation (majority)"},
            {"split": "test", "template_mode": "all", "label": "Test (all)"},
        ]
        model_runs_list = []
        labels = []

        for config_item in configs:
            model_runs: dict = {}
            split_val = config_item["split"]
            template_mode_val = config_item["template_mode"]
            for model_name in model_names:
                print(f"\n{'=' * 60}\nModel: {model_name} ({split_val}/{template_mode_val})\n{'=' * 60}")
                run_specs = [f"{model_name}_{m}" for m in ladder_methods]
                runs = load_runs(
                    run_specs,
                    {
                        "model_name": model_name,
                        "split": split_val,
                        "overwrite": overwrite,
                        "template_mode": template_mode_val,
                    },
                )
                if runs:
                    model_runs[model_name] = runs
                else:
                    warnings.warn(f"No usable runs for model '{model_name}', skipping line.")

            if model_runs:
                model_runs_list.append(model_runs)
                labels.append(config_item["label"])

        if not model_runs_list:
            warnings.warn("No model data found, nothing to plot.")
            return

        suffix = f"_{experiment_name}_side_by_side_{metric}"
        out = resolve_plot_path(output, f"template_count{suffix}.pdf")
        plot_template_count_side_by_side(model_runs_list, labels, out, metric, metric_label, majority_count, all_count)
    else:
        # Original single-plot behavior
        model_runs: dict = {}
        for model_name in model_names:
            print(f"\n{'=' * 60}\nModel: {model_name}\n{'=' * 60}")
            run_specs = [f"{model_name}_{m}" for m in ladder_methods]
            runs = load_runs(
                run_specs,
                {
                    "model_name": model_name,
                    "split": split,
                    "overwrite": overwrite,
                    "template_mode": template_mode,
                },
            )
            if runs:
                model_runs[model_name] = runs
            else:
                warnings.warn(f"No usable runs for model '{model_name}', skipping line.")

        if not model_runs:
            warnings.warn("No model data found, nothing to plot.")
            return

        suffix = f"_{experiment_name}_{template_mode}_{split}_{metric}"
        out = resolve_plot_path(output, f"template_count{suffix}.pdf")
        plot_template_count(model_runs, out, metric, metric_label, majority_count, all_count)


if __name__ == "__main__":
    sys.exit(main())
