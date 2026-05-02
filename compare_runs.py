# Compares multiple runs by loading their pre-computed results (scores.parquet + summary.json).
# If results are missing for a run, calls get_results_for_run to build them first.
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.eval.get_results_for_run import DEFAULT_RESULTS_ROOT, build_results

METRICS = ["em", "rougeL"]


def load_run(run_name: str, model_name: str | None, override: bool = False) -> tuple[pd.DataFrame, dict]:
    run_dir = Path(DEFAULT_RESULTS_ROOT) / run_name
    parquet = run_dir / "scores.parquet"
    summary = run_dir / "summary.json"

    if not (parquet.exists() and summary.exists()) or override:
        if model_name is None:
            raise ValueError(
                f"Results for run '{run_name}' not found at {parquet} and {summary}."
                "Please provide --model-name to compute the results from scratch."
            )
        print(f"[compare] Results missing for '{run_name}', building ...")
        return build_results(run_name, model_name, override=override)

    df = pd.read_parquet(run_dir / "scores.parquet")
    with open(run_dir / "summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    return df, summary


def load_runs(run_names: list[str], model_name: str | None, override: bool) -> dict[str, tuple[pd.DataFrame, dict]]:
    """Load multiple runs. run_specs is a list of (run_name, model_name) pairs."""
    return {run_name: load_run(run_name, model_name, override) for run_name in run_names}


# ── Bootstrap helpers ──────────────────────────────────────────────────────────


def prepare_paired_data(merged_scores: pd.DataFrame, metric: str, aggregate: str) -> pd.DataFrame:
    """
    1) Reduce templates → one score per (run, dataset, example), matching the summary statistic exactly
    2) Align runs (paired per example)

    For best_template/worst_template: pick the single template with the highest/lowest mean per
    (run, dataset), then use its per-example scores — identical to what the summary table reports.
    """
    if aggregate in ("best_template", "worst_template"):
        template_means = (
            merged_scores.groupby(["run", "dataset", "template"])[metric]
            .mean()
            .reset_index()
            .rename(columns={metric: "template_mean"})
        )
        pick = "idxmax" if aggregate == "best_template" else "idxmin"
        selected_idx = getattr(template_means.groupby(["run", "dataset"])["template_mean"], pick)()
        selected_templates = template_means.loc[selected_idx, ["run", "dataset", "template"]]
        per_example_scores = (
            merged_scores.merge(selected_templates, on=["run", "dataset", "template"])
            .groupby(["run", "dataset", "example_id"])[metric]
            .mean()
            .reset_index()
        )
    else:
        per_example_scores = merged_scores.groupby(["run", "dataset", "example_id"])[metric].mean().reset_index()

    expected_n = len(per_example_scores) // 2

    pivoted = (
        per_example_scores.pivot(
            index=["dataset", "example_id"],
            columns="run",
            values=metric,
        )
        .dropna()
        .reset_index()
    )

    if len(pivoted) != expected_n or len(pivoted) == 0:
        warnings.warn(
            f"Paired pivot dropped {expected_n - len(pivoted)} of {expected_n} expected examples "
            "because they are missing in at least one run."
        )

    return pivoted


def bootstrap_macro_diff(
    paired_scores_per_example: pd.DataFrame,
    run_A: str,
    run_B: str,
    n_bootstrap: int,
    desc: str = "",
) -> tuple[bool, bool]:
    """
    Paired bootstrap:
    - resample examples within each dataset
    - compute dataset-level mean difference
    - macro-average across datasets
    Returns (A_better, B_better).
    """
    rng = np.random.default_rng(42)
    dataset_ids = paired_scores_per_example["dataset"].unique()

    dataset_scores = {d: paired_scores_per_example[paired_scores_per_example["dataset"] == d] for d in dataset_ids}

    observed_diff = np.mean([np.mean(dataset_scores[d][run_A].values - dataset_scores[d][run_B].values) for d in dataset_ids])

    bootstrap_diffs = []
    for _ in tqdm(range(n_bootstrap), desc=desc or f"{run_A} vs {run_B}", leave=False):
        dataset_diffs = []
        for d in dataset_ids:
            scores = dataset_scores[d]
            idx = rng.choice(len(scores), len(scores), replace=True)
            dataset_diffs.append(np.mean(scores[run_A].values[idx] - scores[run_B].values[idx]))
        bootstrap_diffs.append(np.mean(dataset_diffs))

    bootstrap_diffs = np.array(bootstrap_diffs)
    # Pivotal (basic) bootstrap CI: corrects for bias in the bootstrap distribution
    ci_lower = 2 * observed_diff - np.percentile(bootstrap_diffs, 97.5)
    ci_upper = 2 * observed_diff - np.percentile(bootstrap_diffs, 2.5)

    return ci_lower > 0, ci_upper < 0


def _build_markdown_table(summary_df: pd.DataFrame, metric: str, best_groups: dict[str, set[str]]) -> str:
    headers = ["Run", "avg", "template std", "best template", "worst template"]
    sorted_runs = summary_df[f"{metric}_avg"].sort_values(ascending=False).index.tolist()

    data_rows = []
    for run_name in sorted_runs:
        avg = summary_df.loc[run_name, f"{metric}_avg"]
        std = summary_df.loc[run_name, f"{metric}_std"]
        best = summary_df.loc[run_name, f"{metric}_best_template"]
        worst = summary_df.loc[run_name, f"{metric}_worst_template"]

        avg_cell = f"**{avg:.4f}**" if run_name in best_groups["avg"] else f"{avg:.4f}"
        std_cell = f"{std:.4f}"
        best_cell = f"**{best:.4f}**" if run_name in best_groups["best_template"] else f"{best:.4f}"
        worst_cell = f"**{worst:.4f}**" if run_name in best_groups["worst_template"] else f"{worst:.4f}"

        data_rows.append([run_name, avg_cell, std_cell, best_cell, worst_cell])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in data_rows),
    ]
    return "\n".join(lines)


def get_bootstrap_results(runs: dict[str, tuple[pd.DataFrame, dict]], n_bootstrap: int, metrics: list[str] = METRICS) -> None:
    comparison_dir = Path(DEFAULT_RESULTS_ROOT) / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    run_names = list(runs.keys())

    stats = ["avg", "std", "worst_template", "best_template"]
    rows = []
    merged_scores_list = []
    for run_name, (run_scores, summary) in runs.items():
        merged_scores_list.append(run_scores)
        row = {"run": run_name}
        for metric in metrics:
            s = summary["overall"][metric]
            for stat in stats:
                row[f"{metric}_{stat}"] = s[stat]
        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("run")
    merged_scores = pd.concat(merged_scores_list, ignore_index=True)

    for metric in metrics:
        best_groups: dict[str, set[str]] = {}
        for stat in stats:
            if stat in ["std"]:
                continue  # for now, only bootstrap on avg and best/worst template scores
            sorted_runs = summary_df[f"{metric}_{stat}"].sort_values(ascending=False).index.tolist()
            best_run = sorted_runs[0]
            best_group = {best_run}

            for other_run in sorted_runs[1:]:
                run_scores = merged_scores[merged_scores["run"].isin([best_run, other_run])]
                paired_scores = prepare_paired_data(run_scores, metric, stat)
                best_is_better, _ = bootstrap_macro_diff(
                    paired_scores,
                    best_run,
                    other_run,
                    n_bootstrap,
                    desc=f"{metric}/{stat}: {best_run} vs {other_run}",
                )
                if not best_is_better:
                    best_group.add(other_run)
                else:
                    break  # runs are sorted by stat; if best > other_run, it is also > all remaining

            best_groups[stat] = best_group

        table = _build_markdown_table(summary_df, metric, best_groups)
        print(f"\n{metric}\n{table}")

        output_path = comparison_dir / f"{'__'.join(run_names)}__{metric}.md"
        output_path.write_text(table, encoding="utf-8")
        print(f"Saved to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare multiple runs. Each run is specified as 'run_name'.")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Runs to compare, e.g. single",
    )
    parser.add_argument(
        "--model-name", type=str, default=None, help="Required if you want to calculate the scores from scratch."
    )
    parser.add_argument("--override", action="store_true", help="Recompute results even if they exist.")
    parser.add_argument("--n-bootstrap", type=int, default=9999, help="Number of bootstrap iterations (default: 9999).")
    parser.add_argument(
        "--metrics", nargs="+", default=METRICS, choices=METRICS, help="Metrics to include in the table (default: all)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = load_runs(args.runs, args.model_name, args.override)
    get_bootstrap_results(runs, args.n_bootstrap, args.metrics)


if __name__ == "__main__":
    main()
