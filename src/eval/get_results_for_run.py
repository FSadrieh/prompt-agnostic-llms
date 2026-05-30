from __future__ import annotations

import argparse
import json
from collections import defaultdict
from glob import glob
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download, list_repo_files
from huggingface_hub.utils import RepositoryNotFoundError
from print_on_steroids import logger
from torchmetrics.text import ROUGEScore
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]
_cfg = yaml.safe_load((_REPO_ROOT / "cfgs" / "base_config.yaml").read_text())
_project_dir = Path(_cfg["project_dir"])
PROJECT_DIR = (_project_dir if _project_dir.is_absolute() else _REPO_ROOT / _project_dir).resolve()

HF_RESULTS_REPO = "prompt-agnostic-language-models/pal-results"

ROUGE = ROUGEScore(rouge_keys=("rougeL",))


def _rouge_l_f1(prediction: str, label: str) -> float:
    ROUGE.reset()
    ROUGE.update(preds=prediction, target=label)
    return ROUGE.compute()["rougeL_fmeasure"].item()


def _truncate_at_non_ascii(text: str) -> str:
    for i, ch in enumerate(text):
        if ord(ch) > 127:
            return text[:i]
    return text


def _calculate_scores(
    payload: dict[str, Any], run_name: str, truncate_at_non_ascii: bool
) -> tuple[dict[str, Any], pd.DataFrame]:
    records = []
    for dataset_id, template_map in tqdm(payload.items()):
        for template_name, examples in template_map.items():
            for example_id, sample in examples.items():
                if truncate_at_non_ascii:
                    response = _truncate_at_non_ascii(sample["response"])
                else:
                    response = sample["response"]
                em = int(response.lower() == sample["label"].lower())
                rouge_l = _rouge_l_f1(response, sample["label"])
                payload[dataset_id][template_name][example_id]["em"] = em
                payload[dataset_id][template_name][example_id]["rougeL"] = rouge_l
                records.append(
                    {
                        "run": run_name,
                        "dataset": dataset_id,
                        "template": template_name,
                        "example_id": int(example_id),
                        "em": em,
                        "rougeL": rouge_l,
                        "prediction": response,
                        "label": sample["label"],
                        "prompt": sample.get("prompt", ""),
                    }
                )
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


def _compute_summary(df: pd.DataFrame, rouge_threshold: float = 0.5) -> dict:
    template_means = df.groupby(["dataset", "template"])[["em", "rougeL"]].mean()

    # Dataset level
    per_dataset: dict[str, Any] = {}
    for dataset in df["dataset"].unique():
        ds_template_means = template_means.loc[dataset]
        ds_examples = df[df["dataset"] == dataset]
        per_dataset[dataset] = {
            "em": _dataset_stats(ds_template_means, ds_examples, "em", threshold=1.0),
            "rougeL": _dataset_stats(ds_template_means, ds_examples, "rougeL", threshold=rouge_threshold),
        }

    # Template level: (dataset, template) -> avg per metric
    per_template: dict[str, Any] = {}
    for (dataset, template), row in template_means.iterrows():
        per_template.setdefault(dataset, {})[template] = {
            "em": round(row["em"], 6),
            "rougeL": round(row["rougeL"], 6),
        }

    overall = defaultdict(dict)
    metrics = list(per_dataset[next(iter(per_dataset))].keys())
    aggregations = list(per_dataset[next(iter(per_dataset))][metrics[0]].keys())
    for metric in metrics:
        for aggregation in aggregations:
            agg_scores = []
            for dataset_score in per_dataset.values():
                score = dataset_score[metric][aggregation]
                if isinstance(score, dict):
                    agg_scores.append(score["score"])
                elif score is not None:
                    agg_scores.append(score)
            if agg_scores:
                overall[metric][aggregation] = round(sum(agg_scores) / len(agg_scores), 6)

    return {"overall": overall, "per_dataset": per_dataset, "per_template": per_template}


def _hf_config_name(run_name: str, split: str) -> str:
    return f"{run_name}__{split}"


def _hf_summary_path(run_name: str, split: str) -> str:
    return f"{run_name}/{split}/summary.json"


def _results_exist_on_hf(run_name: str, split: str) -> bool:
    try:
        files = list(list_repo_files(HF_RESULTS_REPO, repo_type="dataset"))
        return _hf_summary_path(run_name, split) in files
    except (RepositoryNotFoundError, Exception):
        return False


def _load_from_hf(run_name: str, split: str) -> tuple[pd.DataFrame, dict]:
    config_name = _hf_config_name(run_name, split)
    parquet_files = sorted(
        f
        for f in list_repo_files(HF_RESULTS_REPO, repo_type="dataset")
        if f.startswith(f"{config_name}/") and f.endswith(".parquet")
    )
    local_parquets = [hf_hub_download(HF_RESULTS_REPO, p, repo_type="dataset") for p in parquet_files]
    df = pd.concat([pd.read_parquet(p) for p in local_parquets], ignore_index=True)
    local_summary = hf_hub_download(HF_RESULTS_REPO, _hf_summary_path(run_name, split), repo_type="dataset")
    with open(local_summary, encoding="utf-8") as f:
        summary = json.load(f)
    return df, summary


def _upload_to_hf(df: pd.DataFrame, summary: dict, run_name: str, split: str) -> None:
    api = HfApi()
    api.create_repo(HF_RESULTS_REPO, repo_type="dataset", private=True, exist_ok=True)
    Dataset.from_pandas(df).push_to_hub(
        HF_RESULTS_REPO, config_name=_hf_config_name(run_name, split), split="train", private=True
    )
    api.upload_file(
        path_or_fileobj=json.dumps(summary, indent=4).encode("utf-8"),
        path_in_repo=_hf_summary_path(run_name, split),
        repo_id=HF_RESULTS_REPO,
        repo_type="dataset",
    )


def resolve_run_spec(run_spec: str) -> tuple[str, Path | None]:
    """Return (run_name, artifact_path). If run_spec contains a path separator it is treated as a directory path
    and the run name is taken from its final component; otherwise the spec is used as-is."""
    if Path(run_spec).is_absolute() or "/" in run_spec:
        p = Path(run_spec)
        return p.name, p
    return run_spec, None


def get_generation_results(
    run_name: str, model_name: str | None, split: str, artifact_path: Path | None = None
) -> tuple[dict[str, Any], Path]:
    if artifact_path is not None:
        root_dir = artifact_path
    elif model_name:
        root_dir = Path(f"{PROJECT_DIR}/artifacts/{model_name}/{run_name}")
    else:
        raise ValueError(f"Either artifact_path or model_name must be provided to locate artifacts for run '{run_name}'.")
    if split == "test":
        matches = glob(str(root_dir / "*/test_prediction_data.json"))
    else:
        matches = glob(str(root_dir / "*/test_on_val_prediction_data.json"))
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
    truncate_at_non_ascii: bool,
    overwrite: bool = False,
    rouge_threshold: float = 0.5,
    artifact_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    out_dir = Path(PROJECT_DIR) / "results" / run_name / split
    parquet_path = out_dir / "scores.parquet"
    summary_path = out_dir / "summary.json"

    if not overwrite:
        if _results_exist_on_hf(run_name, split):
            logger.info(f"Results for run '{run_name}' and split '{split}' found on Hugging Face Hub. Loading from there.")
            df, summary = _load_from_hf(run_name, split)
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(parquet_path, index=False)
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=4)
            return df, summary

        if parquet_path.exists() and summary_path.exists():
            logger.info(f"Results for run '{run_name}' and split '{split}' found locally. Loading from there.")
            df = pd.read_parquet(parquet_path)
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
            _upload_to_hf(df, summary, run_name, split)
            return df, summary

    if not model_name and artifact_path is None:
        raise ValueError(
            f"Results for run '{run_name}' not found at {parquet_path} and {summary_path}."
            " Please provide --model or a direct artifact path to compute the results from scratch."
        )
    logger.info("Computing results from scratch...")

    generation_results, source_file = get_generation_results(run_name, model_name, split, artifact_path=artifact_path)
    enriched_payload, df = _calculate_scores(generation_results, run_name, truncate_at_non_ascii)

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)

    summary = _compute_summary(df, rouge_threshold=rouge_threshold)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    with open(source_file, "w", encoding="utf-8") as f:
        json.dump(enriched_payload, f)

    _upload_to_hf(df, summary, run_name, split)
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
        truncate_at_non_ascii=args.truncate_at_non_ascii,
    )


if __name__ == "__main__":
    main()
