# Compares all runs for each model by reading cfgs/experiments.yaml.
# For each model, constructs run names as {model_name}_{method} and compares them.
# If results are missing for a run, calls get_results_for_run to build them first.
# Usage: python src/eval/compare_runs.py --config cfgs/experiments.yaml [key=value ...]
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.eval.get_results_for_run import PROJECT_DIR, build_results, resolve_run_spec
from src.eval.t0_heatmap import plot_t0_heatmap
from src.eval.t0_scatter_plot import plot_t0_scatter

# Bootstrap configuration (module-level so the disk cache key can reference it).
N_BOOTSTRAP = 9999
BOOTSTRAP_ALPHA = 0.05 / 10
BOOTSTRAP_SEED = 42

# Significance groups are deterministic given the per-example scores, so cache them to disk and key
# on a content hash. This keeps plot-styling iterations instant without ever serving stale results
# (the hash changes whenever the underlying scores change).
_BOOTSTRAP_CACHE_DIR = Path(PROJECT_DIR) / "results" / "comparisons" / "_bootstrap_cache"

# Shared output dir for the paper figures, so the build_*_plot scripts don't dump PDFs into the cwd.
PLOTS_DIR = Path(PROJECT_DIR) / "results" / "comparisons" / "plots"


def resolve_plot_path(output: str | None, default_name: str) -> str:
    """Resolve where a figure should be saved.

    A bare filename (the script default, or a user-supplied ``output`` without a directory) is placed
    in the shared plots dir under ``project_dir``; an ``output`` that includes a directory is respected
    as-is. The parent directory is created if needed.
    """
    path = Path(output or default_name)
    if path.parent == Path("."):
        path = PLOTS_DIR / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


# Cross-template per-example metrics: name -> (display label, higher_is_better)
CROSS_TEMPLATE_METRICS: dict[str, tuple[str, bool]] = {
    "js_div_gen": ("js div (gen)", False),
    "js_div_lm": ("js div (lm)", False),
    "hidden_sim_gen": ("hidden sim (gen)", True),
    "hidden_sim_lm": ("hidden sim (lm)", True),
    "hidden_sim_margin_gen": ("hidden sim margin (gen)", True),
    "hidden_sim_margin_lm": ("hidden sim margin (lm)", True),
}

# Stats where a lower value indicates more robustness (less spread across templates).
LOWER_IS_BETTER_STATS = {"local_variance", "conditional_local_variance"}

# "Correctness" threshold per metric, matching get_results_for_run.py's _dataset_stats calls
# (em/rank_acc use exact match, rougeL uses build_results' default rouge_threshold).
CORRECTNESS_THRESHOLD = {"em": 1.0, "rank_acc": 1.0, "rougeL": 0.375}


def load_runs(
    run_specs: list[str],
    build_args: dict,
) -> dict[str, tuple[pd.DataFrame, dict]]:
    """Load multiple runs, skipping any that cannot be found or built."""
    result = {}
    for run_spec in run_specs:
        run_name, artifact_path = resolve_run_spec(run_spec)
        try:
            result[run_name] = build_results(run_name, artifact_path=artifact_path, **build_args)
        except (FileNotFoundError, ValueError):
            warnings.warn(f"Skipping run '{run_name}': results not found.")
    return result


# ── Bootstrap helpers ──────────────────────────────────────────────────────────


def prepare_paired_data(merged_scores: pd.DataFrame, metric: str, aggregate: str, threshold: float = 1.0) -> pd.DataFrame:
    """
    1) Reduce templates → one score per (run, dataset, example), matching the summary statistic exactly
    2) Align runs (paired per example)

    For best_template/worst_template: pick the single template with the highest/lowest mean per
    (run, dataset), then use its per-example scores — identical to what the summary table reports.

    For local_variance/conditional_local_variance: reduce templates to the per-example variance of
    `metric` (matching `per_example_var` in get_results_for_run.py). conditional_local_variance is
    further restricted to examples that are "solvable" (at least one template correct) in BOTH runs,
    matching the `per_example_var[per_example_any]` selection in get_results_for_run.py.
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
    elif aggregate in ("local_variance", "conditional_local_variance"):
        per_example_scores = merged_scores.groupby(["run", "dataset", "example_id"])[metric].var(ddof=0).reset_index()
        if aggregate == "conditional_local_variance":
            per_example_any = (
                merged_scores.assign(_correct=merged_scores[metric] >= threshold)
                .groupby(["run", "dataset", "example_id"])["_correct"]
                .any()
            )
            solvable = per_example_any[per_example_any]
            per_example_scores = per_example_scores.merge(
                solvable.rename("_any").reset_index()[["run", "dataset", "example_id"]],
                on=["run", "dataset", "example_id"],
            )
    else:
        per_example_scores = merged_scores.groupby(["run", "dataset", "example_id"])[metric].mean().reset_index()

    pivoted = (
        per_example_scores.pivot(
            index=["dataset", "example_id"],
            columns="run",
            values=metric,
        )
        .dropna()
        .reset_index()
    )

    if aggregate == "conditional_local_variance":
        if pivoted.empty:
            warnings.warn(f"No examples are solvable in both runs for conditional_local_variance ({metric}).")
    else:
        expected_n = len(per_example_scores) // 2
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
    higher_is_better: bool = True,
    desc: str = "",
) -> bool:
    """
    Paired bootstrap:
    - resample examples within each dataset
    - compute dataset-level mean difference
    - macro-average across datasets
    One-sided test at alpha: returns whether run_A is better than run_B.
    If higher_is_better is False (e.g. JS divergence, where lower is better), the sign of the
    difference is flipped so a positive result still means "run_A wins".
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sign = 1.0 if higher_is_better else -1.0
    dataset_ids = paired_scores_per_example["dataset"].unique()

    # Per-dataset signed per-example differences, as plain numpy arrays for vectorized resampling.
    per_dataset_diffs = [
        sign
        * (
            paired_scores_per_example.loc[paired_scores_per_example["dataset"] == d, run_A].to_numpy()
            - paired_scores_per_example.loc[paired_scores_per_example["dataset"] == d, run_B].to_numpy()
        )
        for d in dataset_ids
    ]
    n_datasets = len(per_dataset_diffs)

    observed_diff = float(np.mean([diff.mean() for diff in per_dataset_diffs]))

    # Vectorized paired bootstrap: resample examples within each dataset, macro-average across datasets.
    # Chunked over bootstrap replicates so peak memory stays bounded regardless of dataset size.
    bootstrap_diffs = np.empty(N_BOOTSTRAP)
    chunk = 2000
    for start in range(0, N_BOOTSTRAP, chunk):
        b = min(chunk, N_BOOTSTRAP - start)
        acc = np.zeros(b)
        for diff in per_dataset_diffs:
            n = len(diff)
            idx = rng.integers(0, n, size=(b, n))
            acc += diff[idx].mean(axis=1)
        bootstrap_diffs[start : start + b] = acc / n_datasets

    # Pivotal (basic) bootstrap CI: one-sided bound at 1 - alpha
    upper_pct = 100 * (1 - BOOTSTRAP_ALPHA)
    ci_lower = 2 * observed_diff - np.percentile(bootstrap_diffs, upper_pct)

    return bool(ci_lower > 0)


def _fmt(v) -> str:
    return f"{v:.4f}" if v is not None and not (isinstance(v, float) and v != v) else "N/A"


def _fmt_best(v, run_name: str, best_group: set[str]) -> str:
    s = _fmt(v)
    return f"**{s}**" if s != "N/A" and run_name in best_group else s


def _build_markdown_table_overall(
    summary_df: pd.DataFrame,
    metric: str,
    best_groups: dict[str, set[str]],
    cross_best_groups: dict[str, set[str]],
    output_path: Path,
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
    present_cross_metrics = [m for m in CROSS_TEMPLATE_METRICS if f"{m}_avg" in summary_df.columns]
    for m in present_cross_metrics:
        headers.append(CROSS_TEMPLATE_METRICS[m][0])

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

        row = [
            run_name,
            avg_cell,
            std_cell,
            best_cell,
            worst_cell,
            _fmt(summary_df.loc[run_name, f"{metric}_solvability"]),
            _fmt(summary_df.loc[run_name, f"{metric}_robustness_rate"]),
            _fmt(summary_df.loc[run_name, f"{metric}_conditional_robustness"]),
            _fmt_best(summary_df.loc[run_name, f"{metric}_local_variance"], run_name, best_groups["local_variance"]),
            _fmt_best(
                summary_df.loc[run_name, f"{metric}_conditional_local_variance"],
                run_name,
                best_groups["conditional_local_variance"],
            ),
        ]
        for m in present_cross_metrics:
            row.append(_fmt_best(summary_df.loc[run_name, f"{m}_avg"], run_name, cross_best_groups.get(m, set())))
        data_rows.append(row)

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


def _bootstrap_cache_key(
    split: str,
    template_mode: str,
    stat: str,
    metric: str,
    summary_df: pd.DataFrame,
    merged_scores: pd.DataFrame,
    higher_is_better: bool,
) -> str:
    """Content hash of everything the significance group depends on: the per-example scores of the
    runs under comparison, the summary ordering used to pick the best run, and the bootstrap config."""
    runs = sorted(summary_df.index.tolist())
    sub = (
        merged_scores.loc[merged_scores["run"].isin(runs), ["run", "dataset", "template", "example_id", metric]]
        .sort_values(["run", "dataset", "template", "example_id"])
        .reset_index(drop=True)
    )
    scores_digest = hashlib.sha1(pd.util.hash_pandas_object(sub, index=False).to_numpy().tobytes()).hexdigest()

    order = {run: (None if pd.isna(v) else round(float(v), 8)) for run, v in summary_df[f"{metric}_{stat}"].items()}
    order_digest = hashlib.sha1(json.dumps(order, sort_keys=True).encode()).hexdigest()[:12]

    return (
        f"{split}_{template_mode}_{metric}__{stat}__hib{int(higher_is_better)}__n{N_BOOTSTRAP}__a{BOOTSTRAP_ALPHA}"
        f"__{scores_digest}__{order_digest}"
    )


def get_bootstrap_results(
    split: str,
    template_mode: str,
    stat: str,
    metric: str,
    summary_df: pd.DataFrame,
    merged_scores: pd.DataFrame,
    higher_is_better: bool = True,
    threshold: float = 1.0,
    overwrite_significance: bool = False,
) -> set[str]:
    sorted_runs = summary_df[f"{metric}_{stat}"].dropna().sort_values(ascending=not higher_is_better).index.tolist()
    if not sorted_runs:
        return set()

    cache_key = _bootstrap_cache_key(split, template_mode, stat, metric, summary_df, merged_scores, higher_is_better)
    cache_path = _BOOTSTRAP_CACHE_DIR / f"{cache_key}.json"
    if not overwrite_significance and cache_path.exists():
        try:
            logger.info(f"Loaded CIs from {cache_path}")
            return set(json.loads(cache_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            logger.warning(f"Ignoring unreadable bootstrap cache file {cache_path}; recomputing.")

    logger.info(f"Computing CIs and caching to {cache_path}")
    best_run = sorted_runs[0]
    best_group = {best_run}

    for other_run in sorted_runs[1:]:
        run_scores = merged_scores[merged_scores["run"].isin([best_run, other_run])]
        paired_scores = prepare_paired_data(run_scores, metric, stat, threshold=threshold)
        if paired_scores.empty:
            best_group.add(other_run)
            continue
        best_is_better = bootstrap_macro_diff(
            paired_scores,
            best_run,
            other_run,
            higher_is_better=higher_is_better,
            desc=f"{metric}/{stat}: {best_run} vs {other_run}",
        )
        if not best_is_better:
            best_group.add(other_run)

    _BOOTSTRAP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(sorted(best_group)), encoding="utf-8")

    return best_group


def _check(output_path: Path, overwrite: bool) -> bool:
    if output_path.exists() and not overwrite:
        logger.warning(f"Output file {output_path} already exists. Use overwrite to overwrite it. Skipping...")
        return True
    return False


def build_table(
    runs: dict[str, tuple[pd.DataFrame, dict]],
    split: str,
    template_mode: str,
    overwrite: bool,
    metric: str,
    per_dataset: bool,
    label: str,
    calculate_ci: bool = True,
    overwrite_significance: bool = False,
) -> Path:
    # Output is namespaced by template mode so non-default modes don't clobber the "all" tables,
    # but the bootstrap cache keys off the raw split so they match build_paper_plot.py and are shared.
    result_split = split if template_mode == "all" else f"{split}_{template_mode}"
    comparison_dir = Path(PROJECT_DIR) / "results" / "comparisons" / metric / result_split
    comparison_dir.mkdir(parents=True, exist_ok=True)

    base_output_path = comparison_dir / f"{label}.md"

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
    no_ci_stats = {"std", "solvability", "robustness_rate", "conditional_robustness"}
    run_names = list(runs.keys())
    if per_dataset:
        avg_output_path = base_output_path.with_name(base_output_path.stem + "_per_dataset_avg" + base_output_path.suffix)
        if not _check(avg_output_path, overwrite):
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
        if not _check(worst_best_output_path, overwrite):
            rows = []
            for run_name, (run_scores, summary) in runs.items():
                row = [run_name]
                for dataset in datasets:
                    s = summary["per_dataset"][dataset][metric]
                    row.append(f"{s['worst_template']['score']:.4f} / {s['best_template']['score']:.4f}")
                rows.append(row)
            _save_markdown_table(metric, headers, rows, worst_best_output_path)
        return avg_output_path

    if _check(base_output_path, overwrite):
        return base_output_path

    rows = []
    merged_scores_list = []
    for run_name, (run_scores, summary) in runs.items():
        merged_scores_list.append(run_scores)
        row = {"run": run_name}
        s = summary["overall"][metric]
        for stat in stats:
            row[f"{metric}_{stat}"] = s.get(stat)
        for cross_metric in CROSS_TEMPLATE_METRICS:
            cross_summary = summary["overall"].get(cross_metric)
            if cross_summary:
                row[f"{cross_metric}_avg"] = cross_summary.get("avg")
                row[f"{cross_metric}_std"] = cross_summary.get("std")
        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("run")
    merged_scores = pd.concat(merged_scores_list, ignore_index=True)

    best_groups: dict[str, set[str]] = {stat: set() for stat in stats if stat not in no_ci_stats}
    cross_best_groups: dict[str, set[str]] = {}
    if calculate_ci:
        threshold = CORRECTNESS_THRESHOLD.get(metric, 1.0)
        for stat in stats:
            if stat in no_ci_stats:
                continue
            best_groups[stat] = get_bootstrap_results(
                split,
                template_mode,
                stat,
                metric,
                summary_df,
                merged_scores,
                higher_is_better=stat not in LOWER_IS_BETTER_STATS,
                threshold=threshold,
                overwrite_significance=overwrite_significance,
            )
        for cross_metric, (_, higher_is_better) in CROSS_TEMPLATE_METRICS.items():
            if f"{cross_metric}_avg" in summary_df.columns:
                cross_best_groups[cross_metric] = get_bootstrap_results(
                    split,
                    template_mode,
                    "avg",
                    cross_metric,
                    summary_df,
                    merged_scores,
                    higher_is_better=higher_is_better,
                    overwrite_significance=overwrite_significance,
                )

    _build_markdown_table_overall(summary_df, metric, best_groups, cross_best_groups, base_output_path)
    return base_output_path


@config.parse
def main(cfg: DictConfig) -> None:
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    overwrite: bool = cfg.get("overwrite", False)
    metric: str = cfg.get("metric", "em")
    split: str = cfg.get("split", "test")
    per_dataset: bool = cfg.get("per_dataset", False)
    calculate_ci: bool = cfg.get("calculate_ci", True)
    overwrite_significance: bool = cfg.get("overwrite_significance", False)
    baseline_method: str = cfg.get("baseline_method", "single_1")
    template_mode: str = cfg.get("template_mode", "all")
    assert split in ["test", "val"], "Wrong split given. Choose between test and val"

    for model_name in model_names:
        print(f"\n{'=' * 60}\nModel: {model_name}\n{'=' * 60}")
        run_specs = [f"{model_name}_{method}" for method in methods]
        runs = load_runs(
            run_specs,
            {
                "model_name": model_name,
                "split": split,
                "overwrite": overwrite,
                "template_mode": template_mode,
            },
        )
        if len(runs) < 2:
            warnings.warn(f"Fewer than 2 runs found for model '{model_name}', skipping comparison.")
            continue
        table_path = build_table(
            runs,
            split,
            template_mode,
            overwrite,
            metric,
            per_dataset,
            label=model_name,
            calculate_ci=calculate_ci,
            overwrite_significance=overwrite_significance,
        )
        scatter_path = table_path.with_suffix(".png")
        plot_t0_scatter(runs, output_path=scatter_path, split=split, metric=metric)
        heatmap_path = table_path.with_name(table_path.stem + "_heatmap.png")
        plot_t0_heatmap(
            runs,
            output_path=heatmap_path,
            split=split,
            metric=metric,
            title=model_name,
            baseline=f"{model_name}_{baseline_method}",
        )


if __name__ == "__main__":
    sys.exit(main())
