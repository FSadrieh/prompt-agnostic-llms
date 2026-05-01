from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DEFAULT_RESULTS_PATH = "/sc/projects/sci-aisc/prompt-agnostic-llms/results"
METRICS = ["em", "rougeL"]


@st.cache_data
def discover_and_load_summaries(results_dir: str) -> dict[str, dict]:
    path = Path(results_dir)
    if not path.is_dir():
        return {}
    result = {}
    for subdir in sorted(path.iterdir()):
        if subdir.is_dir() and (subdir / "summary.json").exists() and (subdir / "scores.parquet").exists():
            with open(subdir / "summary.json", encoding="utf-8") as f:
                result[subdir.name] = json.load(f)
    return result


@st.cache_data
def load_run_examples(results_dir: str, run: str) -> pd.DataFrame:
    return pd.read_parquet(Path(results_dir) / run / "scores.parquet")


def _overview_df(summaries: dict[str, dict], metric: str) -> pd.DataFrame:
    skey = metric
    rows = []
    for run, s in summaries.items():
        o = s["overall"][skey]
        rows.append(
            {
                "run": run,
                "metric_mean": o["avg"],
                "std_across_datasets": o["std"],
                "best_template_mean": o["best_template"],
                "worst_template_mean": o["worst_template"],
            }
        )
    return pd.DataFrame(rows)


def _run_dataset_df(summaries: dict[str, dict], metric: str) -> pd.DataFrame:
    skey = metric
    rows = []
    for run, s in summaries.items():
        for dataset, ds in s["per_dataset"].items():
            m = ds[skey]
            rows.append(
                {
                    "run": run,
                    "dataset": dataset,
                    "mean_metric": m["avg"],
                    "std_across_templates": m["std"],
                    "min_across_templates": m["worst_template"]["score"],
                    "max_across_templates": m["best_template"]["score"],
                }
            )
    return pd.DataFrame(rows)


def _run_template_df(summaries: dict[str, dict], dataset: str, metric: str) -> pd.DataFrame:
    skey = metric
    rows = []
    for run, s in summaries.items():
        for template, scores in s.get("per_template", {}).get(dataset, {}).items():
            rows.append({"run": run, "template": template, metric: scores[skey]})
    return pd.DataFrame(rows)


def _run_dataset_for_template_df(summaries: dict[str, dict], template: str, metric: str) -> pd.DataFrame:
    skey = metric
    rows = []
    for run, s in summaries.items():
        for dataset, templates in s.get("per_template", {}).items():
            if template in templates:
                rows.append({"run": run, "dataset": dataset, metric: templates[template][skey]})
    return pd.DataFrame(rows)


def _show_heatmap(data: pd.DataFrame, x_col: str, y_col: str, metric: str, title: str) -> None:
    if data.empty:
        st.info("No data for this view.")
        return
    pivot = (
        data.groupby([y_col, x_col], as_index=False)[metric]
        .mean()
        .pivot(index=y_col, columns=x_col, values=metric)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    if pivot.empty:
        st.info("No data for this view.")
        return
    fig = px.imshow(
        pivot,
        labels={"x": x_col, "y": y_col, "color": f"mean({metric})"},
        text_auto=".3f",
        aspect="auto",
        color_continuous_scale="Viridis",
        title=title,
    )
    fig.update_layout(height=480)
    st.plotly_chart(fig, use_container_width=True)


def render_sidebar(summaries: dict[str, dict]) -> tuple[str, str, str, list[str], bool, int]:
    st.sidebar.header("Controls")
    metric = st.sidebar.selectbox("Metric", METRICS, index=0)

    run_options = sorted(summaries.keys())
    selected_runs = st.sidebar.multiselect("Runs", run_options, default=run_options)
    sel = {r: summaries[r] for r in selected_runs}

    all_datasets = sorted({d for s in sel.values() for d in s.get("per_dataset", {})})
    dataset = st.sidebar.selectbox("Dataset", ["All"] + all_datasets, index=0)

    if dataset == "All":
        all_templates = sorted({t for s in sel.values() for ds in s.get("per_template", {}).values() for t in ds})
    else:
        all_templates = sorted({t for s in sel.values() for t in s.get("per_template", {}).get(dataset, {})})

    template = st.sidebar.selectbox("Template", ["All"] + all_templates, index=0)
    sort_runs = st.sidebar.toggle("Sort runs by performance", value=True)
    example_limit = st.sidebar.slider("Max examples in table", min_value=20, max_value=500, value=100, step=20)
    return metric, dataset, template, selected_runs, sort_runs, example_limit


def main() -> None:
    st.set_page_config(page_title="Prompt Robustness Dashboard", layout="wide")
    st.title("Model Performance and Prompt Robustness")

    with st.sidebar:
        st.subheader("Data Source")
        results_dir = st.text_input("Results folder", value=DEFAULT_RESULTS_PATH)
        summaries = discover_and_load_summaries(results_dir)

    if not summaries:
        st.warning("No runs found. Provide a folder where each subdirectory contains scores.parquet and summary.json.")
        return

    st.caption(f"Loaded {len(summaries)} run(s) from {results_dir}")

    metric, dataset, template, selected_runs, sort_runs, example_limit = render_sidebar(summaries)
    sel = {r: summaries[r] for r in selected_runs}

    if not sel:
        st.info("No runs selected.")
        return

    # Case 1: Dataset = All -> run overview
    if dataset == "All":
        st.subheader("Run Overview")
        overview = _overview_df(sel, metric)
        if sort_runs:
            overview = overview.sort_values("metric_mean", ascending=False)
        else:
            overview = overview.sort_values("run")
        st.dataframe(overview, use_container_width=True, hide_index=True)

        bar = px.bar(overview, x="run", y="metric_mean", title=f"Mean {metric} per run")
        bar.update_layout(height=360)
        st.plotly_chart(bar, use_container_width=True)

        if template == "All":
            rd_df = _run_dataset_df(sel, metric)
            _show_heatmap(
                rd_df,
                x_col="dataset",
                y_col="run",
                metric="mean_metric",
                title=f"Dataset Breakdown: mean({metric}) across runs",
            )

            st.subheader("Robustness (std/min/max across templates)")
            _show_heatmap(
                rd_df,
                x_col="dataset",
                y_col="run",
                metric="std_across_templates",
                title="Template variability: std across templates",
            )
            _show_heatmap(
                rd_df,
                x_col="dataset",
                y_col="run",
                metric="min_across_templates",
                title="Worst template performance: min across templates",
            )
            _show_heatmap(
                rd_df,
                x_col="dataset",
                y_col="run",
                metric="max_across_templates",
                title="Best template performance: max across templates",
            )
        else:
            tmpl_df = _run_dataset_for_template_df(sel, template, metric)
            _show_heatmap(
                tmpl_df,
                x_col="dataset",
                y_col="run",
                metric=metric,
                title=f"Dataset Breakdown for template={template}: mean({metric})",
            )
        return

    # Case 2: Dataset selected, Template = All -> dataset breakdown + robustness
    if template == "All":
        st.subheader(f"Dataset Breakdown: {dataset}")
        rd_df = _run_dataset_df(sel, metric)
        _show_heatmap(rd_df, x_col="dataset", y_col="run", metric="mean_metric", title=f"Run x dataset mean({metric})")

        dataset_robustness = rd_df[rd_df["dataset"] == dataset].copy()
        if sort_runs:
            dataset_robustness = dataset_robustness.sort_values("mean_metric", ascending=False)
        else:
            dataset_robustness = dataset_robustness.sort_values("run")
        st.subheader(f"Robustness for dataset={dataset}")
        st.dataframe(
            dataset_robustness[["run", "mean_metric", "std_across_templates", "min_across_templates"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Std/min are computed across templates for each (run, dataset).")

        rt_df = _run_template_df(sel, dataset, metric)
        _show_heatmap(
            rt_df, x_col="template", y_col="run", metric=metric, title=f"Template performance in {dataset}: mean({metric})"
        )
        return

    # Case 3: Dataset + Template selected -> template/run summary + example drill-down
    st.subheader(f"Template Breakdown: {dataset} / {template}")
    rt_df = _run_template_df(sel, dataset, metric)
    _show_heatmap(
        rt_df, x_col="template", y_col="run", metric=metric, title=f"Run x template mean({metric}) for dataset={dataset}"
    )

    run_summary = rt_df[rt_df["template"] == template].rename(columns={metric: "mean_metric"})[["run", "mean_metric"]]
    if sort_runs:
        run_summary = run_summary.sort_values("mean_metric", ascending=False)
    else:
        run_summary = run_summary.sort_values("run")
    st.dataframe(run_summary, use_container_width=True, hide_index=True)

    drill_run = st.selectbox("Run for example drill-down", sorted(sel.keys()), index=0)
    examples_df = load_run_examples(results_dir, drill_run)
    examples_df = examples_df[(examples_df["dataset"] == dataset) & (examples_df["template"] == template)].copy()

    worst_first = st.toggle("Show worst-performing examples first", value=True)
    if worst_first:
        examples_df = examples_df.sort_values(metric, ascending=True)
    else:
        examples_df = examples_df.sort_values("example_id", ascending=True)

    st.subheader("Individual Examples")
    display_cols = ["prompt", "prediction", "label", metric, "em", "rougeL", "example_id"]
    st.dataframe(
        examples_df[[c for c in display_cols if c in examples_df.columns]].head(example_limit),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Note: prompt may be empty when source prediction JSON does not include prompt text.")


if __name__ == "__main__":
    main()
