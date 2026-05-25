# Compares multiple runs by loading their pre-computed results (scores.parquet + summary.json).
# If results are missing for a run, calls get_results_for_run to build them first.
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from get_results_for_run import PROJECT_DIR, build_results, resolve_run_spec
from t0_scatter_plot import plot_t0_scatter
from tqdm import tqdm

METRICS = ["em", "rougeL"]


def load_runs(
    run_specs: list[str],
    build_args: dict,
) -> dict[str, tuple[pd.DataFrame, dict]]:
    """Load multiple runs. Each spec is either a run name or a path to an artifact directory."""
    result = {}
    for run_spec in run_specs:
        run_name, artifact_path = resolve_run_spec(run_spec)
        result[run_name] = build_results(run_name, artifact_path=artifact_path, **build_args)
    return result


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
            f"because they are missing in at least one run. Runs: {pivoted.columns.tolist()}"
        )

    return pivoted


def bootstrap_macro_diff(
    paired_scores_per_example: pd.DataFrame,
    run_A: str,
    run_B: str,
    desc: str = "",
) -> bool:
    """
    Paired bootstrap:
    - resample examples within each dataset
    - compute dataset-level mean difference
    - macro-average across datasets
    One-sided test at alpha: returns whether run_A is better than run_B.
    """
    n_bootstrap = 9999
    alpha = 0.05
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
    # Pivotal (basic) bootstrap CI: one-sided bound at 1 - alpha
    upper_pct = 100 * (1 - alpha)
    ci_lower = 2 * observed_diff - np.percentile(bootstrap_diffs, upper_pct)

    return ci_lower > 0


def _build_markdown_table_overall(
    summary_df: pd.DataFrame, metric: str, best_groups: dict[str, set[str]], output_path: Path
) -> None:
    headers = [
        "Run",
        "avg",
        "template std",
        "best template",
        "worst template",
        "solvability",
        "robustness rate",
        "cond. robustness",
        "local var",
        "cond. local var",
    ]
    sorted_runs = summary_df[f"{metric}_avg"].sort_values(ascending=False).index.tolist()

    def _fmt(v) -> str:
        return f"{v:.4f}" if v is not None and not (isinstance(v, float) and v != v) else "N/A"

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

        data_rows.append(
            [
                run_name,
                avg_cell,
                std_cell,
                best_cell,
                worst_cell,
                _fmt(summary_df.loc[run_name, f"{metric}_solvability"]),
                _fmt(summary_df.loc[run_name, f"{metric}_robustness_rate"]),
                _fmt(summary_df.loc[run_name, f"{metric}_conditional_robustness"]),
                _fmt(summary_df.loc[run_name, f"{metric}_local_variance"]),
                _fmt(summary_df.loc[run_name, f"{metric}_conditional_local_variance"]),
            ]
        )

    return _save_markdown_table(metric, headers, data_rows, output_path)


def _save_markdown_table(metric, headers: list[str], data_rows: list[list[str]], output_path: Path) -> None:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in data_rows),
    ]
    table = "\n".join(lines)
    print(f"\n{metric}\n{table}")

    output_path.write_text(table, encoding="utf-8")
    print(f"Saved to {output_path}")


def get_bootstrap_results(stat: str, metric: str, summary_df: pd.DataFrame, merged_scores: pd.DataFrame) -> set[str]:
    sorted_runs = summary_df[f"{metric}_{stat}"].sort_values(ascending=False).index.tolist()
    best_run = sorted_runs[0]
    best_group = {best_run}

    for other_run in sorted_runs[1:]:
        run_scores = merged_scores[merged_scores["run"].isin([best_run, other_run])]
        paired_scores = prepare_paired_data(run_scores, metric, stat)
        best_is_better = bootstrap_macro_diff(
            paired_scores,
            best_run,
            other_run,
            desc=f"{metric}/{stat}: {best_run} vs {other_run}",
        )
        if not best_is_better:
            best_group.add(other_run)

    return best_group


def _check(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} already exists. Use --overwrite to overwrite.")


def build_table(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    split: str,
    overwrite: bool,
    metric: str,
    per_dataset: bool,
) -> Path:
    comparison_dir = Path(PROJECT_DIR) / "results" / "comparisons" / metric / split
    comparison_dir.mkdir(parents=True, exist_ok=True)
    run_names = list(runs.keys())

    base_output_path = comparison_dir / f"{'__'.join(run_names)}.md"

    stats = [
        "avg",
        "std",
        "worst_template",
        "best_template",
        "solvability",
        "robustness_rate",
        "conditional_robustness",
        "local_variance",
        "conditional_local_variance",
    ]
    no_ci_stats = {
        "std", "solvability", "robustness_rate", "conditional_robustness", "local_variance", "conditional_local_variance"
    }  # fmt: skip
    if per_dataset:
        avg_output_path = base_output_path.with_name(base_output_path.stem + "_per_dataset_avg" + base_output_path.suffix)
        _check(avg_output_path, overwrite)
        # Write avg table
        datasets = list(runs[run_names[0]][0]["dataset"].unique())
        headers = ["Run"] + datasets
        rows = []
        for run_name, (run_scores, summary) in runs.items():
            row = [run_name]
            for dataset in datasets:
                s = summary["per_dataset"][dataset][metric]
                row.append(f"{s['avg']:.4f}±{s['std']:.4f}")
            rows.append(row)
        _save_markdown_table(metric, headers, rows, avg_output_path)
        # Write worst/best table
        worst_best_output_path = avg_output_path.with_name(
            avg_output_path.stem.replace("avg", "worst_best") + avg_output_path.suffix
        )
        _check(worst_best_output_path, overwrite)
        rows = []
        for run_name, (run_scores, summary) in runs.items():
            row = [run_name]
            for dataset in datasets:
                s = summary["per_dataset"][dataset][metric]
                row.append(f"{s['worst_template']['score']:.4f} / {s['best_template']['score']:.4f}")
            rows.append(row)
        _save_markdown_table(metric, headers, rows, worst_best_output_path)
        return avg_output_path

    _check(base_output_path, overwrite)

    rows = []
    merged_scores_list = []
    for run_name, (run_scores, summary) in runs.items():
        merged_scores_list.append(run_scores)
        row = {"run": run_name}
        s = summary["overall"][metric]
        for stat in stats:
            row[f"{metric}_{stat}"] = s.get(stat)
        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("run")
    merged_scores = pd.concat(merged_scores_list, ignore_index=True)

    best_groups: dict[str, set[str]] = {}
    for stat in stats:
        if stat in no_ci_stats:
            continue
        best_groups[stat] = get_bootstrap_results(stat, metric, summary_df, merged_scores)

    _build_markdown_table_overall(summary_df, metric, best_groups, base_output_path)
    return base_output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare multiple runs. Each run is specified as 'run_name'.")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Runs to compare, e.g. single",
    )
    parser.add_argument("--model", type=str, default=None, help="Required if you want to calculate the scores from scratch.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute results even if they exist.")
    parser.add_argument("--metric", default="em", choices=METRICS, help="Metrics to include in the table (default: all).")
    parser.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
    )
    parser.add_argument(
        "--per-dataset",
        action="store_true",
        help="Aggregate results across datasets.",
    )
    parser.add_argument(
        "--truncate-at-non-ascii",
        action="store_true",
        help="Whether to truncate predictions at the first non-ASCII character before scoring.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = load_runs(
        args.runs,
        {
            "model_name": args.model,
            "split": args.split,
            "overwrite": args.overwrite,
            "truncate_at_non_ascii": args.truncate_at_non_ascii,
        },
    )
    table_path = build_table(runs, args.split, args.overwrite, args.metric, args.per_dataset)
    scatter_path = table_path.with_suffix(".png")
    plot_t0_scatter(runs, output_path=scatter_path, split=args.split, metric=args.metric)


if __name__ == "__main__":
    main()
