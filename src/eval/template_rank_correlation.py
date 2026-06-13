# Template ranking correlation analysis.
#
# 1. For each model:   n_methods × n_methods Kendall's τ matrix (mean ± std across datasets)
# 2. For each method:  n_models  × n_models  Kendall's τ matrix (mean ± std across datasets)
# 3. Outlier datasets: flag datasets with consistently low τ across all pairwise comparisons
#
# Usage: python src/eval/template_rank_correlation.py --config cfgs/experiments.yaml [metric=rougeL]
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.stats import kendalltau
from torchtune import config
from tqdm import tqdm

from src.eval.get_results_for_run import PROJECT_DIR, build_results

# ── Core computation ───────────────────────────────────────────────────────────


def _template_mean_scores(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean metric score per (dataset, template) for one run."""
    return df.groupby(["dataset", "template"])[metric].mean().reset_index().rename(columns={metric: "score"})


def _tau_per_dataset(scores_A: pd.DataFrame, scores_B: pd.DataFrame) -> dict[str, float]:
    """
    Kendall's τ for each dataset between two runs.
    Only includes datasets that share at least 2 templates.
    """
    taus: dict[str, float] = {}
    common_datasets = set(scores_A["dataset"].unique()) & set(scores_B["dataset"].unique())
    for dataset in common_datasets:
        s_A = scores_A[scores_A["dataset"] == dataset].set_index("template")["score"]
        s_B = scores_B[scores_B["dataset"] == dataset].set_index("template")["score"]
        shared = s_A.index.intersection(s_B.index)
        if len(shared) < 2:
            continue
        tau, _ = kendalltau(s_A[shared], s_B[shared])
        taus[dataset] = float(tau)
    return taus


def compute_tau_matrix(
    labels: list[str],
    dfs: dict[str, pd.DataFrame],
    metric: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], dict[str, float]]]:
    """
    Pairwise Kendall's τ matrix over all pairs in `labels`.

    Returns:
        mean_df:     (n x n) symmetric DataFrame of mean τ across datasets
        std_df:      (n x n) symmetric DataFrame of std  τ across datasets
        per_dataset: {(label_A, label_B): {dataset: τ}}  — upper-triangle pairs only
    """
    mean_df = pd.DataFrame(np.nan, index=labels, columns=labels)
    std_df = pd.DataFrame(np.nan, index=labels, columns=labels)
    per_dataset: dict[tuple[str, str], dict[str, float]] = {}

    template_scores = {label: _template_mean_scores(df, metric) for label, df in dfs.items()}

    np.fill_diagonal(mean_df.values, 1.0)
    np.fill_diagonal(std_df.values, 0.0)

    for i, label_A in enumerate(labels):
        for j, label_B in enumerate(labels):
            if j <= i:
                continue
            taus = _tau_per_dataset(template_scores[label_A], template_scores[label_B])
            if not taus:
                continue
            arr = np.array(list(taus.values()))
            m, s = float(np.mean(arr)), float(np.std(arr, ddof=0))
            mean_df.loc[label_A, label_B] = m
            mean_df.loc[label_B, label_A] = m
            std_df.loc[label_A, label_B] = s
            std_df.loc[label_B, label_A] = s
            per_dataset[(label_A, label_B)] = taus

    return mean_df, std_df, per_dataset


# ── Output helpers ─────────────────────────────────────────────────────────────


def _save_tau_matrix(
    mean_df: pd.DataFrame,
    std_df: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    labels = list(mean_df.index)
    headers = [""] + labels
    rows = []
    for row_label in labels:
        row = [row_label]
        for col_label in labels:
            m = mean_df.loc[row_label, col_label]
            s = std_df.loc[row_label, col_label]
            if np.isnan(m):
                row.append("N/A")
            elif row_label == col_label:
                row.append("1.00")
            else:
                row.append(f"{m:.3f}±{s:.3f}")
        rows.append(row)

    lines = [
        f"## {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    table = "\n".join(lines)
    print(f"\n{table}")
    output_path.write_text(table, encoding="utf-8")
    print(f"Saved to {output_path}")


def _build_outlier_table(
    all_pair_taus: list[dict[str, float]],
    low_tau_threshold: float,
) -> pd.DataFrame:
    """
    Aggregate τ values across all pairs to identify problematic datasets.

    A dataset is flagged if its mean τ across all pairs is below `low_tau_threshold`,
    or if more than half of its pairs fall below the threshold.
    """
    dataset_taus: dict[str, list[float]] = {}
    for pair_taus in all_pair_taus:
        for dataset, tau in pair_taus.items():
            dataset_taus.setdefault(dataset, []).append(tau)

    records = []
    for dataset, taus in dataset_taus.items():
        arr = np.array(taus)
        mean_tau = float(np.mean(arr))
        std_tau = float(np.std(arr, ddof=0))
        low_frac = float(np.mean(arr < low_tau_threshold))
        records.append(
            {
                "dataset": dataset,
                "mean_tau": round(mean_tau, 4),
                "std_tau": round(std_tau, 4),
                "low_tau_frac": round(low_frac, 3),
                "n_pairs": len(taus),
                "flagged": mean_tau < low_tau_threshold or low_frac > 0.5,
            }
        )

    return pd.DataFrame(records).sort_values("mean_tau")


def _save_outlier_table(df: pd.DataFrame, title: str, low_tau_threshold: float, output_path: Path) -> None:
    headers = ["Dataset", "mean τ", "std τ", "low-τ frac", "n pairs", "flagged"]
    rows = []
    for _, row in df.iterrows():
        flag_cell = "**YES**" if row["flagged"] else "no"
        rows.append(
            [
                row["dataset"],
                f"{row['mean_tau']:.3f}",
                f"{row['std_tau']:.3f}",
                f"{row['low_tau_frac']:.2f}",
                str(int(row["n_pairs"])),
                flag_cell,
            ]
        )

    n_flagged = int(df["flagged"].sum())
    lines = [
        f"## {title}",
        "",
        f"Threshold: τ < {low_tau_threshold}  |  Flagged: {n_flagged} / {len(df)} datasets",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    table = "\n".join(lines)
    print(f"\n{table}")
    output_path.write_text(table, encoding="utf-8")
    print(f"Saved to {output_path}")


def build_template_agreement_table(
    all_runs: dict[str, pd.DataFrame],
    metric: str,
    model_names: list[str],
) -> pd.DataFrame:
    """
    For each dataset and each model, find the plurality best/worst template across that
    model's methods and report it as "template_name (k/n)".

    The best/worst template for each model is fully independent — it is the template
    most frequently selected as best/worst across the methods trained for that model.

    Returns a DataFrame with columns:
        dataset, n_templates, n_runs,
        best_{model} and worst_{model} for each model  (each cell: "name (k/n)")
    """
    records = []
    for run_name, df in all_runs.items():
        means = df.groupby(["dataset", "template"])[metric].mean()
        for dataset in means.index.get_level_values("dataset").unique():
            ds_means = means[dataset]
            records.append({"run": run_name, "dataset": dataset, "best": ds_means.idxmax(), "worst": ds_means.idxmin()})

    picks = pd.DataFrame(records)

    n_templates_per_dataset: dict[str, int] = {}
    for df in all_runs.values():
        for dataset, grp in df.groupby("dataset"):
            if dataset not in n_templates_per_dataset:
                n_templates_per_dataset[dataset] = grp["template"].nunique()

    rows = []
    for dataset, grp in picks.groupby("dataset"):
        n = len(grp)
        row: dict = {
            "dataset": dataset,
            "n_templates": n_templates_per_dataset.get(dataset, "?"),
            "n_runs": n,
        }
        for model_name in model_names:
            model_grp = grp[grp["run"].str.startswith(f"{model_name}_")]
            nm = len(model_grp)
            if nm == 0:
                row[f"best_{model_name}"] = "N/A"
                row[f"worst_{model_name}"] = "N/A"
            else:
                best_counts = model_grp["best"].value_counts()
                worst_counts = model_grp["worst"].value_counts()
                row[f"best_{model_name}"] = f"{best_counts.idxmax()} ({best_counts.max()}/{nm})"
                row[f"worst_{model_name}"] = f"{worst_counts.idxmax()} ({worst_counts.max()}/{nm})"
        # Global plurality across all runs
        global_best = grp["best"].value_counts()
        global_worst = grp["worst"].value_counts()
        row["best_global"] = f"{global_best.idxmax()} ({global_best.max()}/{n})"
        row["worst_global"] = f"{global_worst.idxmax()} ({global_worst.max()}/{n})"
        rows.append(row)

    return pd.DataFrame(rows).sort_values("dataset")


def _save_template_agreement_table(df: pd.DataFrame, metric: str, model_names: list[str], output_path: Path) -> None:
    headers = (
        ["Dataset", "n templates", "n runs"]
        + [f"best {m}" for m in model_names]
        + [f"worst {m}" for m in model_names]
        + ["best (global)", "worst (global)"]
    )
    rows = [
        [
            row["dataset"],
            str(row["n_templates"]),
            str(row["n_runs"]),
            *[row[f"best_{m}"] for m in model_names],
            *[row[f"worst_{m}"] for m in model_names],
            row["best_global"],
            row["worst_global"],
        ]
        for _, row in df.iterrows()
    ]
    lines = [
        f"## Best/worst template agreement across runs ({metric})",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    table = "\n".join(lines)
    print(f"\n{table}")
    output_path.write_text(table, encoding="utf-8")
    print(f"Saved to {output_path}")


# ── Entry point ────────────────────────────────────────────────────────────────


@config.parse
def main(cfg: DictConfig) -> None:
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    metric: str = cfg.get("metric", "rougeL")
    split: str = cfg.get("split", "test")
    overwrite: bool = cfg.get("overwrite", False)
    low_tau_threshold: float = cfg.get("low_tau_threshold", 0.3)
    template_mode: str = cfg.get("template_mode", "all")
    # Results of non-default template modes live under '<split>_<mode>'
    result_split = split if template_mode == "all" else f"{split}_{template_mode}"

    output_dir = Path(PROJECT_DIR) / "results" / "template_rank_correlation" / metric / result_split
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all available runs up front
    print("Loading runs...")
    all_runs: dict[str, pd.DataFrame] = {}
    for model_name in model_names:
        for method in methods:
            run_name = f"{model_name}_{method}"
            try:
                df, _ = build_results(
                    run_name,
                    model_name=model_name,
                    split=split,
                    overwrite=overwrite,
                    template_mode=template_mode,
                )
                all_runs[run_name] = df
            except (FileNotFoundError, ValueError):
                warnings.warn(f"Skipping run '{run_name}': results not found.")

    all_pair_taus: list[dict[str, float]] = []

    # ── Analysis 1: n_methods × n_methods per model ───────────────────────────
    for model_name in tqdm(model_names, desc="Methods × methods per model"):
        available_methods = [m for m in methods if f"{model_name}_{m}" in all_runs]
        if len(available_methods) < 2:
            warnings.warn(f"Fewer than 2 methods available for model '{model_name}', skipping.")
            continue
        dfs = {method: all_runs[f"{model_name}_{method}"] for method in available_methods}
        mean_df, std_df, per_dataset = compute_tau_matrix(available_methods, dfs, metric)
        _save_tau_matrix(
            mean_df,
            std_df,
            title=f"Method ranking correlation — {model_name} ({metric})",
            output_path=output_dir / f"methods_{model_name}.md",
        )
        all_pair_taus.extend(per_dataset.values())

    # ── Analysis 2: n_models × n_models per method ────────────────────────────
    for method in tqdm(methods, desc="Models × models per method"):
        available_models = [m for m in model_names if f"{m}_{method}" in all_runs]
        if len(available_models) < 2:
            warnings.warn(f"Fewer than 2 models available for method '{method}', skipping.")
            continue
        dfs = {model: all_runs[f"{model}_{method}"] for model in available_models}
        mean_df, std_df, per_dataset = compute_tau_matrix(available_models, dfs, metric)
        _save_tau_matrix(
            mean_df,
            std_df,
            title=f"Model ranking correlation — {method} ({metric})",
            output_path=output_dir / f"models_{method}.md",
        )
        all_pair_taus.extend(per_dataset.values())

    # ── Analysis 3: outlier datasets ──────────────────────────────────────────
    if all_pair_taus:
        outliers_df = _build_outlier_table(all_pair_taus, low_tau_threshold)
        _save_outlier_table(
            outliers_df,
            title="Outlier datasets — low template ranking consistency",
            low_tau_threshold=low_tau_threshold,
            output_path=output_dir / "outlier_datasets.md",
        )

    # ── Analysis 4: best/worst template agreement across runs ─────────────────
    if all_runs:
        agreement_df = build_template_agreement_table(all_runs, metric, model_names)
        _save_template_agreement_table(agreement_df, metric, model_names, output_dir / "template_agreement.md")


if __name__ == "__main__":
    sys.exit(main())
