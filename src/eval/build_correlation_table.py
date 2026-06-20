"""
Cross-template metric <-> accuracy correlation tables for the prompt-robustness paper.

Where build_margin_accuracy_plot.py draws one scatter per (x_metric, x_view, x_split,
y_stat) combination, this script tabulates the Spearman rho for *all* combinations at
once, so the strongest correlation can be spotted without paging through many figures.

Two cross-template metrics each get their own table (kept separate since they are not
comparable to each other):
    margin   table: x = hidden-state margin
    js_div   table: x = JS divergence
and each is produced once per y_metric (rougeL, rank_acc) -> 4 tables total.

Within one table:
    rows    = model x view (view: prompt = generation-time, label = teacher-forced)
    columns = split (test/val) x y_stat (avg/clv), each holding rho with all methods
              and rho with the outlier method excluded (coin for margin, ppcl for js_div,
              matching build_margin_accuracy_plot.py's OUTLIER_METHOD)

Usage:
    python src/eval/build_correlation_table.py --config cfgs/experiments.yaml
    python src/eval/build_correlation_table.py --config cfgs/experiments.yaml y_metrics=[rougeL]
    python src/eval/build_correlation_table.py --config cfgs/experiments.yaml output_dir=results/tables
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from torchtune import config

from src.eval.compare_runs import load_runs

# x_metric -> (cross-template metric key prefix, outlier method excluded from "no outlier" rho)
X_METRICS: dict[str, tuple[str, str]] = {
    "margin": ("hidden_sim_margin", "coin"),
    "js_div": ("js_div", "ppcl"),
}
X_METRIC_LABELS: dict[str, str] = {"margin": "hidden-state margin", "js_div": "JS divergence"}

# view key in the metric name -> display label
VIEW_LABELS: dict[str, str] = {"gen": "prompt", "lm": "label"}

Y_STAT_KEY: dict[str, str] = {"avg": "avg", "clv": "conditional_local_variance"}
Y_METRIC_LABELS: dict[str, str] = {"rougeL": "ROUGE-L", "rank_acc": "Logit ranking acc."}

SPLITS = ["test", "val"]
Y_STATS = ["avg", "clv"]


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, computed without scipy."""
    rx = pd.Series(x).rank()
    ry = pd.Series(y).rank()
    return float(np.corrcoef(rx, ry)[0, 1])


def _rho_pair(entries: list[dict], outlier_method: str) -> tuple[Optional[float], Optional[float]]:
    """(rho with all methods, rho excluding outlier_method); None if too few points."""
    if len(entries) < 2:
        return None, None
    xs = np.array([e["x"] for e in entries])
    ys = np.array([e["y"] for e in entries])
    rho_all = _spearman(xs, ys)
    others = [e for e in entries if e["method"] != outlier_method]
    rho_no_outlier = (
        _spearman(np.array([e["x"] for e in others]), np.array([e["y"] for e in others])) if len(others) >= 2 else None
    )
    return rho_all, rho_no_outlier


def _collect_entries(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    model_name: str,
    methods: list[str],
    x_metric_key: str,
    y_metric: str,
    y_stat_key: str,
) -> list[dict]:
    entries: list[dict] = []
    for m in methods:
        run_name = f"{model_name}_{m}"
        if run_name not in runs:
            continue
        _, summary = runs[run_name]
        x_val = summary["overall"].get(x_metric_key, {}).get("avg")
        y_val = summary["overall"].get(y_metric, {}).get(y_stat_key)
        if x_val is None or y_val is None:
            continue
        entries.append({"method": m, "x": x_val, "y": y_val})
    return entries


def build_table(
    model_names: list[str],
    methods: list[str],
    x_kind: str,
    y_metric: str,
    template_mode: str,
    overwrite: bool,
) -> pd.DataFrame:
    """Rows: (model, view). Columns: MultiIndex (split, y_stat, rho_kind)."""
    x_prefix, outlier_method = X_METRICS[x_kind]
    views = ["gen", "lm"]

    columns = pd.MultiIndex.from_product([SPLITS, Y_STATS, ["all", "no_outlier"]], names=["split", "y_stat", "rho"])
    row_index = pd.MultiIndex.from_product([model_names, views], names=["model", "view"])
    table = pd.DataFrame(index=row_index, columns=columns, dtype=float)

    runs_by_model_split: dict[tuple[str, str], dict] = {}
    for model_name in model_names:
        run_specs = [f"{model_name}_{m}" for m in methods]
        for split in SPLITS:
            runs_by_model_split[(model_name, split)] = load_runs(
                run_specs,
                {"model_name": model_name, "split": split, "overwrite": overwrite, "template_mode": template_mode},
            )

    for model_name in model_names:
        for view in views:
            x_metric_key = f"{x_prefix}_{view}"
            for split in SPLITS:
                runs = runs_by_model_split[(model_name, split)]
                for y_stat in Y_STATS:
                    entries = _collect_entries(runs, model_name, methods, x_metric_key, y_metric, Y_STAT_KEY[y_stat])
                    if not entries:
                        continue
                    rho_all, rho_no_outlier = _rho_pair(entries, outlier_method)
                    table.loc[(model_name, view), (split, y_stat, "all")] = rho_all
                    table.loc[(model_name, view), (split, y_stat, "no_outlier")] = rho_no_outlier

    table = table.dropna(how="all")
    return table


def to_latex(table: pd.DataFrame, x_kind: str, y_metric: str, outlier_method: str) -> str:
    """Booktabs LaTeX with split/y_stat header groups; rho_all and rho_no_outlier as adjacent columns.

    Splits with no data at all (e.g. val for rank_acc, which is never computed) are dropped so the
    table carries no all-empty columns. A trailing aggregate row reports the mean |rho| per column
    (|.| because the sign flips between prompt/label views, so a signed mean would cancel out)."""
    # Keep only splits that actually have data, so rank_acc tables don't carry empty val columns.
    splits = [s for s in SPLITS if table[s].notna().any().any()]
    y_stats = Y_STATS

    lines: list[str] = []
    lines.append("\\begin{tabular}{ll" + "rr" * (len(splits) * len(y_stats)) + "}")
    lines.append("\\toprule")

    # Header row 1: split groups
    header1 = ["", ""]
    for split in splits:
        header1.append(f"\\multicolumn{{{2 * len(y_stats)}}}{{c}}{{{split}}}")
    lines.append(" & ".join(header1) + " \\\\")
    cmid = []
    col = 3
    for _ in splits:
        cmid.append(f"\\cmidrule(lr){{{col}-{col + 2 * len(y_stats) - 1}}}")
        col += 2 * len(y_stats)
    lines.append("".join(cmid))

    # Header row 2: y_stat groups
    header2 = ["", ""]
    for _ in splits:
        for y_stat in y_stats:
            header2.append(f"\\multicolumn{{2}}{{c}}{{{y_stat}}}")
    lines.append(" & ".join(header2) + " \\\\")
    cmid = []
    col = 3
    for _ in splits:
        for _ in y_stats:
            cmid.append(f"\\cmidrule(lr){{{col}-{col + 1}}}")
            col += 2
    lines.append("".join(cmid))

    # Header row 3: rho_all / rho_no_outlier
    header3 = ["model", "view"]
    for _ in splits:
        for _ in y_stats:
            header3 += ["$\\rho$", f"$\\rho_{{\\setminus {outlier_method}}}$"]
    lines.append(" & ".join(header3) + " \\\\")
    lines.append("\\midrule")

    prev_model = None
    for (model_name, view), row in table.iterrows():
        model_cell = model_name if model_name != prev_model else ""
        prev_model = model_name
        cells = [model_cell, VIEW_LABELS.get(view, view)]
        for split in splits:
            for y_stat in y_stats:
                for rho_kind in ["all", "no_outlier"]:
                    val = row.get((split, y_stat, rho_kind))
                    cells.append(f"{val:+.2f}" if pd.notna(val) else "--")
        lines.append(" & ".join(cells) + " \\\\")

    # Aggregate row: mean |rho| per column across all (model, view) rows.
    lines.append("\\midrule")
    agg_cells = ["\\multicolumn{2}{l}{mean $|\\rho|$}"]
    for split in splits:
        for y_stat in y_stats:
            for rho_kind in ["all", "no_outlier"]:
                col = table[(split, y_stat, rho_kind)].abs()
                agg_cells.append(f"{col.mean():.2f}" if col.notna().any() else "--")
    lines.append(" & ".join(agg_cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def to_overview_latex(tables: dict[str, pd.DataFrame]) -> str:
    """Compact main-body overview: one row per (x-metric, readout position), cells = signed mean rho
    across models. Aggregated per view (not pooled) -- the sign is consistent across models within a
    row, so the signed mean keeps direction (margin: +avg/-clv; JS div: -avg/+clv) and exposes the
    prompt/label flip as a sign change between the two rows of each metric. (The appendix full tables
    pool both views, so there |rho| is used to avoid the prompt/label signs cancelling.)
    ROUGE-L only; rank_acc and the per-model detail live in the appendix full tables.

    `tables` maps x_kind -> the full per-(model, view) table from build_table (for this y_metric)."""
    splits = SPLITS  # both test and val exist for ROUGE-L
    y_stats = Y_STATS

    lines: list[str] = []
    lines.append("\\begin{tabular}{ll" + "rr" * (len(splits) * len(y_stats)) + "}")
    lines.append("\\toprule")

    header1 = ["", ""] + [f"\\multicolumn{{{2 * len(y_stats)}}}{{c}}{{{s}}}" for s in splits]
    lines.append(" & ".join(header1) + " \\\\")
    cmid, col = [], 3
    for _ in splits:
        cmid.append(f"\\cmidrule(lr){{{col}-{col + 2 * len(y_stats) - 1}}}")
        col += 2 * len(y_stats)
    lines.append("".join(cmid))

    header2 = ["", ""] + [f"\\multicolumn{{2}}{{c}}{{{ys}}}" for _ in splits for ys in y_stats]
    lines.append(" & ".join(header2) + " \\\\")
    cmid, col = [], 3
    for _ in splits:
        for _ in y_stats:
            cmid.append(f"\\cmidrule(lr){{{col}-{col + 1}}}")
            col += 2
    lines.append("".join(cmid))

    header3 = ["metric", "readout"]
    for _ in splits:
        for _ in y_stats:
            header3 += ["$\\overline{\\rho}$", "$\\overline{\\rho}_{\\setminus o}$"]
    lines.append(" & ".join(header3) + " \\\\")
    lines.append("\\midrule")

    for x_kind, table in tables.items():
        prev_metric = None
        for view in ["gen", "lm"]:
            view_rows = table.xs(view, level="view")
            metric_cell = X_METRIC_LABELS[x_kind] if x_kind != prev_metric else ""
            prev_metric = x_kind
            cells = [metric_cell, VIEW_LABELS.get(view, view)]
            for split in splits:
                for y_stat in y_stats:
                    for rho_kind in ["all", "no_outlier"]:
                        col_vals = view_rows[(split, y_stat, rho_kind)]
                        cells.append(f"{col_vals.mean():+.2f}" if col_vals.notna().any() else "--")
            lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


@config.parse
def main(cfg: DictConfig) -> None:
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    overwrite: bool = cfg.get("overwrite", False)
    y_metrics: list[str] = list(cfg.get("y_metrics", ["rougeL", "rank_acc"]))
    overview_metric: str = cfg.get("overview_metric", "rougeL")
    output_dir: str = cfg.get("output_dir", ".")

    # Cross-template metrics only exist for majority-mode runs.
    template_mode = "majority"

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    overview_tables: dict[str, pd.DataFrame] = {}
    for x_kind in X_METRICS:
        _, outlier_method = X_METRICS[x_kind]
        for y_metric in y_metrics:
            table = build_table(model_names, methods, x_kind, y_metric, template_mode, overwrite)
            if table.empty:
                warnings.warn(f"No data for x_metric='{x_kind}', y_metric='{y_metric}', skipping.")
                continue
            latex = to_latex(table, x_kind, y_metric, outlier_method)
            out_path = Path(output_dir) / f"correlation_table_{x_kind}_{y_metric}.tex"
            out_path.write_text(latex)
            print(f"Saved: {out_path}")
            if y_metric == overview_metric:
                overview_tables[x_kind] = table

    # Compact main-body overview (ROUGE-L only, mean |rho| per x-metric x readout position).
    if overview_tables:
        overview = to_overview_latex(overview_tables)
        overview_path = Path(output_dir) / f"correlation_overview_{overview_metric}.tex"
        overview_path.write_text(overview)
        print(f"Saved: {overview_path}")


if __name__ == "__main__":
    sys.exit(main())
