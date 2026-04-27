from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import pandas as pd
import plotly.express as px
import streamlit as st

DEFAULT_ARTIFACTS_ROOT = "/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts"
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


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_as_text(v) for v in value)
    if isinstance(value, dict):
        if "content" in value:
            return _as_text(value["content"])
        return json.dumps(value, ensure_ascii=True)
    return str(value)


@lru_cache(maxsize=100_000)
def _rouge_l_f1(prediction: str, label: str) -> float:
    pred_tokens = prediction.lower().split()
    label_tokens = label.lower().split()
    if not pred_tokens or not label_tokens:
        return 0.0

    # O(n*m) dynamic programming with two rolling rows.
    prev = [0] * (len(label_tokens) + 1)
    for p_tok in pred_tokens:
        curr = [0] * (len(label_tokens) + 1)
        for j, l_tok in enumerate(label_tokens, start=1):
            if p_tok == l_tok:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr

    lcs = prev[-1]
    precision = lcs / len(pred_tokens)
    recall = lcs / len(label_tokens)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def _compute_em(prediction: str, label: str) -> float:
    return float(prediction.strip().lower() == label.strip().lower())


def _extract_sample_fields(sample: dict[str, Any]) -> tuple[str, str, str, float | None, float | None]:
    prediction = _as_text(
        sample.get("prediction")
        or sample.get("response")
        or sample.get("pred")
        or sample.get("output")
        or sample.get("generated_text")
    )
    label = _as_text(sample.get("label") or sample.get("target") or sample.get("gold") or sample.get("answer"))
    prompt = _as_text(sample.get("prompt") or sample.get("input") or sample.get("question") or "")

    em_raw = sample.get("em")
    rouge_raw = sample.get("rougeL", sample.get("rouge"))

    em = float(em_raw) if em_raw is not None else None
    rouge_l = float(rouge_raw) if rouge_raw is not None else None
    return prediction, label, prompt, em, rouge_l


def _iter_examples(examples: Any):
    if isinstance(examples, dict):
        for example_id, sample in examples.items():
            yield example_id, sample
    elif isinstance(examples, list):
        for idx, sample in enumerate(examples):
            yield idx, sample


def _parse_prediction_payload(payload: dict[str, Any], run_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, template_map in payload.items():
        if not isinstance(template_map, dict):
            continue
        for template, examples in template_map.items():
            for example_id, sample in _iter_examples(examples):
                if not isinstance(sample, dict):
                    continue

                prediction, label, prompt, em_raw, rouge_raw = _extract_sample_fields(sample)
                em = em_raw if em_raw is not None else _compute_em(prediction, label)
                rouge_l = rouge_raw if rouge_raw is not None else _rouge_l_f1(prediction, label)

                rows.append(
                    {
                        "run": run_name,
                        "dataset": str(dataset),
                        "template": str(template),
                        "example_id": str(example_id),
                        "prediction": prediction,
                        "label": label,
                        "prompt": prompt,
                        "em": float(em),
                        "rougeL": float(rouge_l),
                    }
                )
    return rows


def _run_name_from_file(file_path: Path, root_path: Path) -> str:
    try:
        rel_parent = file_path.parent.relative_to(root_path)
        run_name = str(rel_parent).replace("\\", "/")
    except ValueError:
        run_name = file_path.parent.name
    return run_name or file_path.stem


def _candidate_json_files(root_dir: str) -> list[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []

    candidates: list[Path] = []
    for pattern in ("**/*prediction_data*.json", "**/generation_results*.json"):
        candidates.extend(root.glob(pattern))

    unique_sorted = sorted(set(p for p in candidates if p.is_file()))
    filtered = [p for p in unique_sorted if "wandb" not in p.parts]
    return filtered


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
def load_tidy_dataframe(root_dir: str, max_files: int) -> tuple[pd.DataFrame, list[str]]:
    root = Path(root_dir)
    files = _candidate_json_files(root_dir)
    if max_files > 0:
        files = files[:max_files]

    all_rows: list[dict[str, Any]] = []
    loaded_files: list[str] = []

    for json_file in files:
        try:
            with json_file.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError, TypeError):
            continue

        if not isinstance(payload, dict):
            continue

        run_name = _run_name_from_file(json_file, root)
        rows = _parse_prediction_payload(payload, run_name)
        if not rows:
            continue

        all_rows.extend(rows)
        loaded_files.append(str(json_file))

    if not all_rows:
        return pd.DataFrame(columns=TARGET_COLUMNS), loaded_files

    df = pd.DataFrame(all_rows)
    return _normalize_tidy_dataframe(df), loaded_files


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
    return pd.DataFrame(overview).sort_values(by=["metric_mean"], ascending=False)


def _robustness_by_run_dataset(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    grouped = df.groupby(["run", "dataset", "template"], as_index=False)[metric].mean()
    robustness = grouped.groupby(["run", "dataset"], as_index=False).agg(
        mean_metric=(metric, "mean"),
        std_across_templates=(metric, "std"),
        min_across_templates=(metric, "min"),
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
        data_mode = st.radio(
            "Load data from",
            ["Artifacts directory", "Downloaded bundle"],
            index=0,
        )
        if data_mode == "Artifacts directory":
            root_dir = st.text_input("Artifacts root directory", value=DEFAULT_ARTIFACTS_ROOT)
            max_files = st.number_input(
                "Max files to load (0 = all)",
                min_value=0,
                max_value=5000,
                value=200,
                step=50,
            )
            df, loaded_files = load_tidy_dataframe(root_dir=root_dir, max_files=int(max_files))
        else:
            bundle_path = st.text_input("Bundle file or folder", value=DEFAULT_BUNDLE_PATH)
            df, resolved_bundle_file = load_bundle_dataframe(bundle_path=bundle_path)
            loaded_files = [resolved_bundle_file] if resolved_bundle_file else []

    if data_mode == "Downloaded bundle" and not loaded_files:
        st.warning("Bundle not found or unreadable. Provide a file path or folder containing dashboard_data.*")
        return

    if data_mode == "Artifacts directory" and not loaded_files:
        st.warning("No compatible JSON files were loaded. Check the artifacts path or file naming patterns.")
        st.caption("Expected nested shape: dataset -> template -> example_id -> {response/prediction, label, ...}.")
        return

    if data_mode == "Downloaded bundle" and loaded_files:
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
            st.subheader("Robustness Summary per (run, dataset)")
            st.dataframe(robustness.sort_values(["run", "dataset"]), use_container_width=True, hide_index=True)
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
