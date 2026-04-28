from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd
import plotly.express as px
import streamlit as st

DEFAULT_BUNDLE_PATH = "dashboard_bundle"
TARGET_COLUMNS = [
    "run",
    "dataset",
    "template",
    "example_id",
    "prediction",
    "label",
    "prompt",
    "em",
    "rougeL",
]
ROW_ID_COLUMNS = ["run", "dataset", "template", "example_id"]
BUNDLE_DATA_FILENAMES = (
    "dashboard_data.parquet",
    "dashboard_data.jsonl.gz",
    "dashboard_data.jsonl",
    "dashboard_data.csv",
)


def _normalize_tidy_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=TARGET_COLUMNS)

    normalized = df.copy()
    for col in TARGET_COLUMNS:
        if col not in normalized.columns:
            normalized[col] = (
                "" if col in {"run", "dataset", "template", "example_id", "prediction", "label", "prompt"} else 0.0
            )

    for col in ["run", "dataset", "template", "example_id", "prediction", "label", "prompt"]:
        normalized[col] = normalized[col].astype(str)
    normalized["em"] = pd.to_numeric(normalized["em"], errors="coerce").fillna(0.0)
    normalized["rougeL"] = pd.to_numeric(normalized["rougeL"], errors="coerce").fillna(0.0)
    normalized = normalized.drop_duplicates(subset=ROW_ID_COLUMNS, keep="last")
    return normalized[TARGET_COLUMNS]


def _resolve_bundle_data_file(bundle_path: str) -> Path | None:
    path = Path(bundle_path)
    if path.is_file():
        return path
    if path.is_dir():
        for filename in BUNDLE_DATA_FILENAMES:
            candidate = path / filename
            if candidate.is_file():
                return candidate
    return None


@st.cache_data(show_spinner=True)
def load_bundle_dataframe(bundle_path: str) -> tuple[pd.DataFrame, str | None]:
    resolved = _resolve_bundle_data_file(bundle_path)
    if resolved is None:
        return pd.DataFrame(columns=TARGET_COLUMNS), None

    try:
        if resolved.suffix == ".parquet":
            df = pd.read_parquet(resolved)
        elif resolved.suffix == ".csv":
            df = pd.read_csv(resolved)
        else:
            # Supports .jsonl and .jsonl.gz
            df = pd.read_json(resolved, lines=True, compression="infer")
    except (OSError, ValueError):
        return pd.DataFrame(columns=TARGET_COLUMNS), None

    return _normalize_tidy_dataframe(df), str(resolved)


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


def _overview_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    per_run_dataset = df.groupby(["run", "dataset"], as_index=False)[metric].mean()
    overview = per_run_dataset.groupby("run", as_index=False).agg(
        metric_mean=(metric, "mean"),
        std_across_datasets=(metric, "std"),
    )
    overview["std_across_datasets"] = overview["std_across_datasets"].fillna(0.0)

    per_run_dataset_template = df.groupby(["run", "dataset", "template"], as_index=False)[metric].mean()
    best_template = (
        per_run_dataset_template.sort_values(by=["run", "dataset", metric], ascending=[True, True, False])
        .groupby(["run", "dataset"], as_index=False)
        .first()
        .rename(columns={"template": "best_template", metric: "best_metric"})
    )
    worst_template = (
        per_run_dataset_template.sort_values(by=["run", "dataset", metric], ascending=[True, True, True])
        .groupby(["run", "dataset"], as_index=False)
        .first()
        .rename(columns={"template": "worst_template", metric: "worst_metric"})
    )

    template_summary = best_template.merge(worst_template, on=["run", "dataset"], how="outer")

    per_run_templates = template_summary.groupby("run", as_index=False).agg(
        best_template_mean=("best_metric", "mean"),
        worst_template_mean=("worst_metric", "mean"),
    )

    overview = overview.merge(per_run_templates, on="run", how="left")
    return pd.DataFrame(overview).sort_values(by=["metric_mean"], ascending=False)


def _robustness_by_run_dataset(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    grouped = df.groupby(["run", "dataset", "template"], as_index=False)[metric].mean()
    robustness = grouped.groupby(["run", "dataset"], as_index=False).agg(
        mean_metric=(metric, "mean"),
        std_across_templates=(metric, "std"),
        min_across_templates=(metric, "min"),
        max_across_templates=(metric, "max"),
    )
    robustness["std_across_templates"] = robustness["std_across_templates"].fillna(0.0)
    return pd.DataFrame(robustness)


def render_sidebar(df: pd.DataFrame) -> tuple[str, str, str, list[str], bool, int]:
    st.sidebar.header("Controls")
    metric = st.sidebar.selectbox("Metric", ["em", "rougeL"], index=0)

    run_options = sorted(df["run"].unique().tolist())
    selected_runs = st.sidebar.multiselect("Runs", run_options, default=run_options)

    run_filtered = df[df["run"].isin(selected_runs)] if selected_runs else df.iloc[0:0]

    dataset_options = ["All"] + sorted(run_filtered["dataset"].unique().tolist())
    dataset = st.sidebar.selectbox("Dataset", dataset_options, index=0)

    if dataset == "All":
        template_candidates = sorted(run_filtered["template"].unique().tolist())
    else:
        template_candidates = sorted(run_filtered.loc[run_filtered["dataset"] == dataset, "template"].unique().tolist())

    template = st.sidebar.selectbox("Template", ["All"] + template_candidates, index=0)
    sort_runs = st.sidebar.toggle("Sort runs by performance", value=True)
    example_limit = st.sidebar.slider("Max examples in table", min_value=20, max_value=500, value=100, step=20)
    return metric, dataset, template, selected_runs, sort_runs, example_limit


def main() -> None:
    st.set_page_config(page_title="Prompt Robustness Dashboard", layout="wide")
    st.title("Model Performance and Prompt Robustness")

    with st.sidebar:
        st.subheader("Data Source")
        bundle_path = st.text_input("Bundle file or folder", value=DEFAULT_BUNDLE_PATH)
        df, resolved_bundle_file = load_bundle_dataframe(bundle_path=bundle_path)
        loaded_files = [resolved_bundle_file] if resolved_bundle_file else []

    if not loaded_files:
        st.warning("Bundle not found or unreadable. Provide a file path or folder containing dashboard_data.*")
        return

    if loaded_files:
        st.caption(f"Loaded bundle file: {loaded_files[0]}")

    if df.empty:
        st.warning("Loaded data is empty.")
        return

    st.caption(
        f"Loaded {len(df):,} examples from {len(loaded_files)} file(s) | "
        f"runs={df['run'].nunique()} datasets={df['dataset'].nunique()} templates={df['template'].nunique()}"
    )

    metric, dataset, template, selected_runs, sort_runs, example_limit = render_sidebar(df)
    work_df = pd.DataFrame(df[df["run"].isin(selected_runs)] if selected_runs else df.iloc[0:0])

    if work_df.empty:
        st.info("No rows match current run selection.")
        return

    # Case 1: Dataset = All -> run overview.
    if dataset == "All":
        st.subheader("Run Overview")
        overview = _overview_table(work_df, metric)
        if not sort_runs:
            overview = overview.sort_values(by=["run"])
        st.dataframe(overview, use_container_width=True, hide_index=True)

        bar = px.bar(overview, x="run", y="metric_mean", title=f"Mean {metric} per run")
        bar.update_layout(height=360)
        st.plotly_chart(bar, use_container_width=True)

        if template == "All":
            _show_heatmap(
                work_df,
                x_col="dataset",
                y_col="run",
                metric=metric,
                title=f"Dataset Breakdown: mean({metric}) across runs",
            )

            robustness = _robustness_by_run_dataset(work_df, metric)
            st.subheader("Robustness (std/min/max across templates)")
            _show_heatmap(
                robustness,
                x_col="dataset",
                y_col="run",
                metric="std_across_templates",
                title="Template variability: std across templates",
            )
            _show_heatmap(
                robustness,
                x_col="dataset",
                y_col="run",
                metric="min_across_templates",
                title="Worst template performance: min across templates",
            )
            _show_heatmap(
                robustness,
                x_col="dataset",
                y_col="run",
                metric="max_across_templates",
                title="Best template performance: max across templates",
            )
        else:
            template_df = cast(pd.DataFrame, work_df[work_df["template"] == template])
            _show_heatmap(
                template_df,
                x_col="dataset",
                y_col="run",
                metric=metric,
                title=f"Dataset Breakdown for template={template}: mean({metric})",
            )
        return

    dataset_df = cast(pd.DataFrame, work_df[work_df["dataset"] == dataset])
    if dataset_df.empty:
        st.info("No rows for selected dataset.")
        return

    # Case 2: Dataset selected, Template = All -> dataset breakdown + robustness table.
    if template == "All":
        st.subheader(f"Dataset Breakdown: {dataset}")
        _show_heatmap(
            work_df,
            x_col="dataset",
            y_col="run",
            metric=metric,
            title=f"Run x dataset mean({metric})",
        )

        robustness_all = _robustness_by_run_dataset(work_df, metric)
        dataset_robustness = cast(pd.DataFrame, robustness_all[robustness_all["dataset"] == dataset].copy())
        if sort_runs:
            dataset_robustness = dataset_robustness.sort_values(by=["mean_metric"], ascending=False)
        else:
            dataset_robustness = dataset_robustness.sort_values(by=["run"])

        st.subheader(f"Robustness for dataset={dataset}")
        st.dataframe(
            dataset_robustness[["run", "mean_metric", "std_across_templates", "min_across_templates"]],
            use_container_width=True,
            hide_index=True,
        )

        st.caption("Std/min are computed across templates for each (run, dataset).")

        # Optional: show the selected dataset's template-level heatmap for quick diagnosis.
        _show_heatmap(
            dataset_df,
            x_col="template",
            y_col="run",
            metric=metric,
            title=f"Template performance in {dataset}: mean({metric})",
        )
        return

    # Case 3 + 4: Dataset + Template selected -> template/run summary + example drill-down.
    selected_df = cast(pd.DataFrame, dataset_df[dataset_df["template"] == template])
    if selected_df.empty:
        st.info("No rows for current dataset/template selection.")
        return

    st.subheader(f"Template Breakdown: {dataset} / {template}")

    run_template_summary = cast(pd.DataFrame, dataset_df.groupby(["run", "template"], as_index=False)[metric].mean())
    _show_heatmap(
        run_template_summary,
        x_col="template",
        y_col="run",
        metric=metric,
        title=f"Run x template mean({metric}) for dataset={dataset}",
    )

    selected_template_summary = cast(pd.DataFrame, selected_df.groupby("run", as_index=False)[metric].mean())
    selected_template_summary = cast(pd.DataFrame, selected_template_summary.rename(columns={metric: "mean_metric"}))
    if sort_runs:
        selected_template_summary = selected_template_summary.sort_values("mean_metric", ascending=False)
    else:
        selected_template_summary = selected_template_summary.sort_values("run")
    st.dataframe(selected_template_summary, use_container_width=True, hide_index=True)

    run_options = sorted(selected_df["run"].unique().tolist())
    drill_run = st.selectbox("Run for example drill-down", run_options, index=0)

    examples_df = cast(pd.DataFrame, selected_df[selected_df["run"] == drill_run].copy())
    worst_first = st.toggle("Show worst-performing examples first", value=True)
    if worst_first:
        examples_df = examples_df.sort_values(by=[metric], ascending=True)
    else:
        examples_df = examples_df.sort_values(by=["example_id"], ascending=True)

    st.subheader("Individual Examples")
    st.dataframe(
        examples_df[["prompt", "prediction", "label", metric, "em", "rougeL", "example_id"]].head(example_limit),
        use_container_width=True,
        hide_index=True,
    )

    st.caption("Note: prompt may be empty when source prediction JSON does not include prompt text.")


if __name__ == "__main__":
    main()
