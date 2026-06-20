"""
Method x model rank heatmap for the prompt-robustness paper.

Rows = methods (all_shuffled, all_in_one_batch, one_at_a_time, ppcl, coin, single),
columns = models, cells = within-column rank (1 = best, diverging green->red) or
z-scored avg metric (diverging around 0). One glance shows which methods are
consistently strong/weak vs. which flip rank depending on the model (e.g. PPCL
best on one model, worst on another -> "no universal recipe").

Reads model names, methods, and settings from cfgs/experiments.yaml and pulls
run summaries via the same machinery as build_paper_plot.py / build_ppcl_coin_plots.py
so the numbers always match the tables. All methods listed in cfgs/experiments.yaml
(including single_0/1/2, ties, dare_ties) are shown as separate rows.

Usage:
    python src/eval/build_method_model_heatmap.py --config cfgs/experiments.yaml
    python src/eval/build_method_model_heatmap.py --config cfgs/experiments.yaml cell_type=zscore
    python src/eval/build_method_model_heatmap.py --config cfgs/experiments.yaml metrics=[em,rougeL]
"""

from __future__ import annotations

import sys
import warnings
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from omegaconf import DictConfig
from torchtune import config

from src.eval.compare_runs import load_runs, resolve_plot_path

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
    }
)

METRIC_LABEL: dict[str, str] = {
    "em": "EM",
    "rougeL": "ROUGE-L",
    "rank_acc": "Logit Ranking",
}

# Top-to-bottom order of methods. All methods from cfgs/experiments.yaml are shown.
DISPLAY_ORDER = [
    "single_0",
    "single_1",
    "single_2",
    "all_shuffled",
    "all_in_one_batch",
    "one_at_a_time",
    "ppcl",
    "coin",
    "ties",
    "dare_ties",
]
LABELS = {
    "single_0": "single first template (baseline)",
    "single_1": "single second template",
    "single_2": "single third template",
    "all_shuffled": "all-shuffled",
    "all_in_one_batch": "all-in-one-batch",
    "one_at_a_time": "one-at-a-time",
    "ppcl": "PPCL",
    "coin": "CoIN",
    "ties": "TIES-Merging",
    "dare_ties": "DARE TIES",
}


def load_table(
    model_names: list[str],
    methods: list[str],
    split: str,
    template_mode: str,
    metric: str,
    overwrite: bool,
) -> pd.DataFrame:
    """method x model matrix of avg `metric` (rows ordered by DISPLAY_ORDER)."""
    table: dict[str, dict[str, float]] = {}
    for model_name in model_names:
        run_specs = [f"{model_name}_{m}" for m in methods]
        runs = load_runs(
            run_specs,
            {"model_name": model_name, "split": split, "overwrite": overwrite, "template_mode": template_mode},
        )
        for method in methods:
            run_name = f"{model_name}_{method}"
            if run_name in runs:
                table.setdefault(method, {})[model_name] = runs[run_name][1]["overall"][metric]["avg"]

    rows = [m for m in DISPLAY_ORDER if m in table]
    return pd.DataFrame({m: table[m] for m in rows}).T.reindex(columns=model_names)


def _cell_values(df: pd.DataFrame, cell_type: str) -> tuple[pd.DataFrame, dict]:
    """Per-column transform plus colormap/normalization/colorbar settings."""
    if cell_type == "rank":
        n = df.shape[0]
        # rank 1 = best (highest avg); remap to n - rank + 1 so best -> n (green), worst -> 1 (red)
        ranks = df.rank(axis=0, ascending=False, method="min")
        cells = n - ranks + 1
        norm = TwoSlopeNorm(vmin=0.5, vcenter=(n + 1) / 2, vmax=n + 0.5) if n > 1 else None
        return cells, {"cmap": "RdYlGn", "norm": norm, "cbar_label": "rank", "ranks": ranks}
    elif cell_type == "zscore":
        mean = df.mean(axis=0)
        std = df.std(axis=0).replace(0, 1.0)
        cells = (df - mean) / std
        vmax = max(0.5, float(np.nanmax(np.abs(cells.to_numpy()))))
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        return cells, {"cmap": "RdYlGn", "norm": norm, "cbar_label": "z-score (within model)", "ranks": None}
    raise ValueError(f"Unknown cell_type: {cell_type}")


def plot_heatmap(tables: dict[str, pd.DataFrame], cell_type: str, output_path: str) -> None:
    metrics = list(tables.keys())
    methods = tables[metrics[0]].index.tolist()
    n_rows = len(methods)
    n_cols = tables[metrics[0]].shape[1]

    fig, axes = plt.subplots(1, len(metrics), figsize=((2.0 * n_cols + 1.4) * len(metrics), 0.55 * n_rows + 1.4), squeeze=False)
    axes = axes[0]

    for ax, metric in zip(axes, metrics):
        df = tables[metric]
        cells, style = _cell_values(df, cell_type)
        im = ax.imshow(cells.to_numpy(), cmap=style["cmap"], norm=style["norm"], aspect="auto")

        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                val = df.iat[i, j]
                if pd.isna(val):
                    continue
                text = f"{val * 100:.1f}"
                if style["ranks"] is not None and not pd.isna(style["ranks"].iat[i, j]):
                    text = f"#{int(style['ranks'].iat[i, j])}\n{text}"
                ax.text(j, i, text, ha="center", va="center", fontsize=10, color="black")

        ax.set_xticks(range(df.shape[1]))
        ax.set_xticklabels(df.columns, rotation=0, fontsize=11)
        ax.set_yticks(range(df.shape[0]))
        ax.set_yticklabels([LABELS.get(m, m) for m in methods] if ax is axes[0] else [""] * n_rows, fontsize=11)
        ax.set_title(METRIC_LABEL.get(metric, metric), fontsize=13)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(style["cbar_label"], fontsize=10)
        cbar.ax.tick_params(length=0)
        if style["ranks"] is not None:
            n = df.shape[0]
            cbar.set_ticks([1.0, n])
            cbar.set_ticklabels(["worst", "best"])

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {output_path}")
    plt.close(fig)


@config.parse
def main(cfg: DictConfig) -> None:
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    split: str = cfg.get("split", "test")
    template_mode: str = cfg.get("template_mode", "all")
    overwrite: bool = cfg.get("overwrite", False)
    cell_type: str = cfg.get("cell_type", "rank")
    metrics: list[str] = list(cfg.metrics) if "metrics" in cfg else [cfg.get("metric", "rank_acc")]
    output: Optional[str] = cfg.get("output", None)

    tables: dict[str, pd.DataFrame] = {}
    for metric in metrics:
        df = load_table(model_names, methods, split, template_mode, metric, overwrite)
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            warnings.warn(f"No data found for metric '{metric}', skipping.")
            continue
        tables[metric] = df

    if not tables:
        warnings.warn("No data found for any metric, nothing to plot.")
        return

    out = resolve_plot_path(output, f"method_model_heatmap_{cell_type}_{'_'.join(tables.keys())}_{split}_{template_mode}.pdf")
    plot_heatmap(tables, cell_type, out)


if __name__ == "__main__":
    sys.exit(main())
