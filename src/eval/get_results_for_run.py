from __future__ import annotations

import argparse
import json
from collections import defaultdict
from glob import glob
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from print_on_steroids import logger
from torchmetrics.text import ROUGEScore
from tqdm import tqdm

from src.eval.upload_to_hf import (
    load_results_from_hf,
    results_exist_on_hf,
    upload_results_to_hf,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_cfg = yaml.safe_load((_REPO_ROOT / "cfgs" / "base_config.yaml").read_text())
_project_dir = Path(_cfg["project_dir"])
PROJECT_DIR = (_project_dir if _project_dir.is_absolute() else _REPO_ROOT / _project_dir).resolve()

ROUGE = ROUGEScore(rouge_keys=("rougeL",))


def _rouge_l_f1(prediction: str, label: str) -> float:
    ROUGE.reset()
    ROUGE.update(preds=prediction, target=label)
    return ROUGE.compute()["rougeL_fmeasure"].item()


# Per-example (cross-template) metrics stored under top-level "__...__" payload keys, each split into "gen"/"lm".
CROSS_TEMPLATE_METRIC_KEYS: dict[str, tuple[str, str]] = {
    "js_div_gen": ("__js_div__", "gen"),
    "js_div_lm": ("__js_div__", "lm"),
    "hidden_sim_gen": ("__hidden_sim__", "gen"),
    "hidden_sim_lm": ("__hidden_sim__", "lm"),
    "hidden_sim_margin_gen": ("__hidden_sim_margin__", "gen"),
    "hidden_sim_margin_lm": ("__hidden_sim_margin__", "lm"),
}


def _calculate_scores(payload: dict[str, Any], run_name: str) -> tuple[dict[str, Any], pd.DataFrame]:
    cross_template_metrics = {
        metric_name: payload.get(payload_key, {}).get(sub_key, {})
        for metric_name, (payload_key, sub_key) in CROSS_TEMPLATE_METRIC_KEYS.items()
    }

    records = []
    for dataset_id, template_map in tqdm(payload.items()):
        if dataset_id.startswith("__") and dataset_id.endswith("__"):
            continue
        for template_name, examples in template_map.items():
            for example_id, sample in examples.items():
                em = sample.get("em")
                rouge_l = sample.get("rougeL")
                em = em if em is not None else int(sample["response"].lower() == sample["label"].lower())
                rouge_l = rouge_l if rouge_l is not None else _rouge_l_f1(sample["response"], sample["label"])
                rank_acc = sample.get("rank_correct")
                payload[dataset_id][template_name][example_id]["em"] = em
                payload[dataset_id][template_name][example_id]["rougeL"] = rouge_l
                record = {
                    "run": run_name,
                    "dataset": dataset_id,
                    "template": template_name,
                    "example_id": int(example_id),
                    "em": em,
                    "rougeL": rouge_l,
                    "rank_acc": float(rank_acc) if rank_acc is not None else float("nan"),
                    "rank_predicted_text": sample.get("rank_predicted_text", ""),
                    "prediction": sample["response"],
                    "label": sample["label"],
                    "prompt": sample.get("prompt", ""),
                }
                for metric_name, values in cross_template_metrics.items():
                    record[metric_name] = values.get(dataset_id, {}).get(example_id)
                records.append(record)
    return payload, pd.DataFrame(records)


def _dataset_stats(template_means: pd.DataFrame, example_scores: pd.DataFrame, metric: str, threshold: float = 1.0) -> dict:
    vals = template_means[metric]
    worst_name, best_name = vals.idxmin(), vals.idxmax()
    worst_case = example_scores.groupby("example_id")[metric].min().mean()
    best_case = example_scores.groupby("example_id")[metric].max().mean()

    per_example_var = example_scores.groupby("example_id")[metric].var(ddof=0)

    correct = example_scores[metric] >= threshold
    grp_correct = correct.groupby(example_scores["example_id"])
    per_example_any = grp_correct.any()
    per_example_all = grp_correct.all()
    per_example_frac = grp_correct.mean()

    local_variance = per_example_var.mean()
    contested = (per_example_frac > 0) & (per_example_frac < 1)
    conditional_local_variance = per_example_var[contested].mean() if contested.any() else None

    return {
        "avg": round(vals.mean(), 6),
        "std": round(vals.std(ddof=0), 6),
        "worst_template": {"name": worst_name, "score": round(vals[worst_name], 6)},
        "best_template": {"name": best_name, "score": round(vals[best_name], 6)},
        "expected_worst_case": round(worst_case, 6),
        "expected_best_case": round(best_case, 6),
        "local_variance": round(float(local_variance), 6),
        "conditional_local_variance": round(float(conditional_local_variance), 6)
        if conditional_local_variance is not None
        else None,
        "solvability": round(float(per_example_any.mean()), 6),
        "robustness_rate": round(float((per_example_all | ~per_example_any).mean()), 6),
        "conditional_robustness": round(float(per_example_all[per_example_any].mean()), 6) if per_example_any.any() else None,
    }


def _per_example_stats(example_scores: pd.DataFrame, metric: str) -> dict | None:
    """Cross-template per-example quantities (JS divergence, hidden state similarity/margin), so only avg/std
    across examples make sense."""
    per_example = example_scores.groupby("example_id")[metric].mean().dropna()
    if per_example.empty:
        return None
    return {"avg": round(float(per_example.mean()), 6), "std": round(float(per_example.std(ddof=0)), 6)}


def _compute_summary(df: pd.DataFrame, rouge_threshold: float = 0.5) -> dict:
    has_rank_acc = "rank_acc" in df.columns and df["rank_acc"].notna().any()
    cross_template_metrics = [m for m in CROSS_TEMPLATE_METRIC_KEYS if m in df.columns and df[m].notna().any()]
    metric_cols = ["em", "rougeL"] + (["rank_acc"] if has_rank_acc else [])
    template_means = df.groupby(["dataset", "template"])[metric_cols].mean()

    # Dataset level
    per_dataset: dict[str, Any] = {}
    for dataset in df["dataset"].unique():
        ds_template_means = template_means.loc[dataset]
        ds_examples = df[df["dataset"] == dataset]
        per_dataset[dataset] = {
            "em": _dataset_stats(ds_template_means, ds_examples, "em", threshold=1.0),
            "rougeL": _dataset_stats(ds_template_means, ds_examples, "rougeL", threshold=rouge_threshold),
        }
        if has_rank_acc:
            ds_rank_examples = ds_examples.dropna(subset=["rank_acc"])
            if not ds_rank_examples.empty:
                ds_rank_template_means = ds_template_means.dropna(subset=["rank_acc"])
                per_dataset[dataset]["rank_acc"] = _dataset_stats(
                    ds_rank_template_means, ds_rank_examples, "rank_acc", threshold=1.0
                )
        for metric_name in cross_template_metrics:
            stats = _per_example_stats(ds_examples, metric_name)
            if stats is not None:
                per_dataset[dataset][metric_name] = stats

    # Template level: (dataset, template) -> avg per metric
    per_template: dict[str, Any] = {}
    for (dataset, template), row in template_means.iterrows():
        template_data: dict[str, Any] = {"em": round(row["em"], 6), "rougeL": round(row["rougeL"], 6)}
        if has_rank_acc and not pd.isna(row["rank_acc"]):
            template_data["rank_acc"] = round(row["rank_acc"], 6)
        per_template.setdefault(dataset, {})[template] = template_data

    # Collect all metric keys across datasets (rank_acc may not be present in every dataset)
    all_metrics: set[str] = set()
    for dataset_stats in per_dataset.values():
        all_metrics.update(dataset_stats.keys())
    first_metric_stats = next(iter(next(iter(per_dataset.values())).values()))
    aggregations = list(first_metric_stats.keys())

    overall: dict[str, dict] = defaultdict(dict)
    for metric in all_metrics:
        for aggregation in aggregations:
            agg_scores = []
            for dataset_score in per_dataset.values():
                if metric not in dataset_score or aggregation not in dataset_score[metric]:
                    continue
                score = dataset_score[metric][aggregation]
                if isinstance(score, dict):
                    agg_scores.append(score["score"])
                elif score is not None:
                    agg_scores.append(score)
            if agg_scores:
                overall[metric][aggregation] = round(sum(agg_scores) / len(agg_scores), 6)

    return {"overall": dict(overall), "per_dataset": per_dataset, "per_template": per_template}


def resolve_run_spec(run_spec: str) -> tuple[str, Path | None]:
    """Return (run_name, artifact_path). If run_spec contains a path separator it is treated as a directory path
    and the run name is taken from its final component; otherwise the spec is used as-is."""
    if Path(run_spec).is_absolute() or "/" in run_spec:
        p = Path(run_spec)
        return p.name, p
    return run_spec, None


def get_generation_results(
    run_name: str, model_name: str | None, split: str, artifact_path: Path | None = None, template_mode: str = "all"
) -> tuple[dict[str, Any], Path]:
    if artifact_path is not None:
        root_dir = artifact_path
    elif model_name:
        root_dir = Path(f"{PROJECT_DIR}/artifacts/{model_name}/{run_name}")
    else:
        raise ValueError(f"Either artifact_path or model_name must be provided to locate artifacts for run '{run_name}'.")
    suffix = "" if template_mode == "all" else f"_{template_mode}"
    if split == "test":
        matches = glob(str(root_dir / f"*/test_prediction_data{suffix}.json"))
    else:
        matches = glob(str(root_dir / f"*/test_on_val_prediction_data{suffix}.json"))
    if not matches:
        raise FileNotFoundError(f"No {split} prediction data found for run '{run_name}' at expected path: {root_dir}")
    if len(matches) > 1:
        raise ValueError(
            f"Multiple files found for run '{run_name}' at expected path: {root_dir}. "
            f"Please ensure there is only one matching file. Found files: {matches}"
        )
    file = Path(matches[0])

    with open(file, "r", encoding="utf-8") as f:
        return json.load(f), file


def build_results(
    run_name: str,
    model_name: str | None,
    split: str,
    overwrite: bool = False,
    rouge_threshold: float = 0.5,
    artifact_path: Path | None = None,
    template_mode: str = "all",
) -> tuple[pd.DataFrame, dict]:
    # Non-default template modes get their own namespace so they don't overwrite the "all" results
    result_split = split if template_mode == "all" else f"{split}_{template_mode}"
    out_dir = Path(PROJECT_DIR) / "results" / run_name / result_split
    parquet_path = out_dir / "scores.parquet"
    summary_path = out_dir / "summary.json"

    if not overwrite:
        if results_exist_on_hf(run_name, result_split):
            logger.info(
                f"Results for run '{run_name}' and split '{result_split}' found on Hugging Face Hub. Loading from there."
            )
            df, summary = load_results_from_hf(run_name, result_split)
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(parquet_path, index=False)
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=4)
            return df, summary

        if parquet_path.exists() and summary_path.exists():
            logger.info(f"Results for run '{run_name}' and split '{result_split}' found locally. Loading from there.")
            df = pd.read_parquet(parquet_path)
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
            upload_results_to_hf(df, summary, run_name, result_split)
            return df, summary

    if not model_name and artifact_path is None:
        raise ValueError(
            f"Results for run '{run_name}' not found at {parquet_path} and {summary_path}."
            " Please provide --model or a direct artifact path to compute the results from scratch."
        )
    logger.info("Computing results from scratch...")

    generation_results, source_file = get_generation_results(
        run_name, model_name, split, artifact_path=artifact_path, template_mode=template_mode
    )
    enriched_payload, df = _calculate_scores(generation_results, run_name)

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)

    summary = _compute_summary(df, rouge_threshold=rouge_threshold)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    with open(source_file, "w", encoding="utf-8") as f:
        json.dump(enriched_payload, f)

    upload_results_to_hf(df, summary, run_name, result_split)
    return df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Get results for a specific run.")
    parser.add_argument("run_name", type=str, help="Run name or path to the artifact directory.")
    parser.add_argument(
        "--model", type=str, default=None, help="Model name (required when computing from scratch without a path)."
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing results if present.")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val"],
    )
    parser.add_argument(
        "--template-mode",
        type=str,
        default="all",
        help="eval_template_mode the run was tested with. Non-default modes are stored under '<split>_<mode>'.",
    )
    parser.add_argument(
        "--rouge-threshold",
        type=float,
        default=0.5,
        help="Threshold for binarizing ROUGE-L scores in local metrics (default: 0.5)",
    )
    parser.add_argument(
        "--truncate-at-non-ascii",
        action="store_true",
        help="Whether to truncate predictions at the first non-ASCII character before scoring.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name, artifact_path = resolve_run_spec(args.run_name)
    build_results(
        run_name,
        args.model,
        args.split,
        overwrite=args.overwrite,
        rouge_threshold=args.rouge_threshold,
        artifact_path=artifact_path,
        template_mode=args.template_mode,
    )


if __name__ == "__main__":
    main()
