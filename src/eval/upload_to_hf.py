from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download, list_repo_files
from huggingface_hub.utils import RepositoryNotFoundError

HF_MODELS_ORG = "prompt-agnostic-language-models"
HF_RESULTS_REPO = f"{HF_MODELS_ORG}/pal-results"

_CHECKPOINT_IGNORE_PATTERNS = [
    "training_state.pt",
    "metrics.json",
    "test_metrics.json",
    "test_on_val_metrics.json",
    "prediction_data.json",
    "test_prediction_data.json",
    "test_on_val_prediction_data.json",
    "original/*",
]


def _hf_config_name(run_name: str, split: str) -> str:
    return f"{run_name}__{split}"


def _hf_summary_path(run_name: str, split: str) -> str:
    return f"{run_name}/{split}/summary.json"


def results_exist_on_hf(run_name: str, split: str) -> bool:
    try:
        files = list(list_repo_files(HF_RESULTS_REPO, repo_type="dataset"))
        return _hf_summary_path(run_name, split) in files
    except (RepositoryNotFoundError, Exception):
        return False


def load_results_from_hf(run_name: str, split: str) -> tuple[pd.DataFrame, dict]:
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


def upload_results_to_hf(df: pd.DataFrame, summary: dict, run_name: str, split: str) -> None:
    api = HfApi()
    api.create_repo(HF_RESULTS_REPO, repo_type="dataset", exist_ok=True)
    Dataset.from_pandas(df).push_to_hub(HF_RESULTS_REPO, config_name=_hf_config_name(run_name, split), split="train")
    api.upload_file(
        path_or_fileobj=json.dumps(summary, indent=4).encode("utf-8"),
        path_in_repo=_hf_summary_path(run_name, split),
        repo_id=HF_RESULTS_REPO,
        repo_type="dataset",
    )


def upload_checkpoint_to_hf(checkpoint_dir: Path | str, run_name: str) -> None:
    api = HfApi()
    repo_id = f"{HF_MODELS_ORG}/{run_name}"
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=checkpoint_dir,
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=_CHECKPOINT_IGNORE_PATTERNS,
    )
