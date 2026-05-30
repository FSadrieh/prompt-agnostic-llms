"""Sync benchmark datasets between local storage and HuggingFace Hub.

Push: uploads each local directory as a separate config named
      <split>_<tokenizer>_<variant>_<suffix_underscored> with a single HF split "train".
Pull: restores the same directory layout from the hub.

This avoids HF's cross-split feature-schema validation, since test and train
splits have different columns (test has generation_label and prompt).

Load example:
    load_dataset("frederic-sadrieh/pal-benchmark", "train_llama3_batched_10240_64_filtered_all")
"""

import argparse
import os
from pathlib import Path

import yaml
from datasets import load_dataset, load_from_disk

REPO_ROOT = Path(__file__).resolve().parent.parent
_cfg = yaml.safe_load((REPO_ROOT / "cfgs" / "base_config.yaml").read_text())

DATASETS = [
    ("test", "llama3_tokenizer", "batched", "full/32/filtered/all"),
    ("test", "qwen3_tokenizer", "batched", "full/32/filtered/all"),
    ("train", "llama3_tokenizer", "batched", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "coin", "10240/64/filtered/majority"),
    ("train", "llama3_tokenizer", "ppcl", "10240/64/filtered/majority"),
    ("train", "llama3_tokenizer", "single_all_random", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "single_all_random", "10240/64/filtered/majority"),
    ("train", "llama3_tokenizer", "single_all_templates_per_batch", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "single_one", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "single_one_template_per_batch", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "batched", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "coin", "10240/64/filtered/majority"),
    ("train", "qwen3_tokenizer", "ppcl", "10240/64/filtered/majority"),
    ("train", "qwen3_tokenizer", "single_all_random", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "single_all_random", "10240/64/filtered/majority"),
    ("train", "qwen3_tokenizer", "single_all_templates_per_batch", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "single_one", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "single_one_template_per_batch", "10240/64/filtered/all"),
    ("validation", "llama3_tokenizer", "batched", "2048/32/filtered/all"),
    ("validation", "qwen3_tokenizer", "batched", "2048/32/filtered/all"),
]


def _tokenizer_prefix(tokenizer_dir: str) -> str:
    return tokenizer_dir.replace("_tokenizer", "")


def _config_name(hf_split: str, tokenizer_dir: str, variant: str, suffix: str) -> str:
    return f"{hf_split}_{_tokenizer_prefix(tokenizer_dir)}_{variant}_{suffix.replace('/', '_')}"


def _resolve_data_dir(data_dir: str | None) -> Path:
    configured_project_dir = Path(_cfg["project_dir"])
    if not configured_project_dir.is_absolute():
        configured_project_dir = (REPO_ROOT / configured_project_dir).resolve()

    candidate = data_dir or os.environ.get("DATA_DIR") or _cfg.get("data_dir")
    if candidate:
        candidate_path = Path(candidate)
        return candidate_path if candidate_path.is_absolute() else (configured_project_dir / candidate_path).resolve()

    return configured_project_dir / "data"


def push(repo_id: str, data_dir: str | None, dry_run: bool, method: str | None) -> None:
    base = _resolve_data_dir(data_dir) / _cfg["dataset_name"]
    for hf_split, tokenizer_dir, variant, suffix in DATASETS:
        if method and method != variant:
            continue

        local_path = base / hf_split / tokenizer_dir / variant / suffix
        name = _config_name(hf_split, tokenizer_dir, variant, suffix)

        print(f"{name}  ←  {local_path}")

        if not local_path.exists():
            print("  SKIP: path does not exist")
            continue

        if dry_run:
            continue

        ds = load_from_disk(str(local_path))
        ds.push_to_hub(repo_id, config_name=name, split="train", private=True)
        print(f"  pushed {len(ds)} rows")


def pull(repo_id: str, data_dir: str | None, dry_run: bool, overwrite: bool, method: str | None) -> None:
    base = _resolve_data_dir(data_dir) / _cfg["dataset_name"]
    for hf_split, tokenizer_dir, variant, suffix in DATASETS:
        if method and method != variant:
            continue

        name = _config_name(hf_split, tokenizer_dir, variant, suffix)
        local_path = base / hf_split / tokenizer_dir / variant / suffix

        print(f"{name}  →  {local_path}")

        if local_path.exists() and not overwrite:
            print("  SKIP: already exists (use --overwrite to re-download)")
            continue

        if dry_run:
            continue

        ds = load_dataset(repo_id, name, split="train")
        local_path.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(str(local_path))
        print(f"  saved {len(ds)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push or pull benchmark datasets to/from HuggingFace Hub.")
    parser.add_argument("--repo-id", default="frederic-sadrieh/pal-benchmark")
    parser.add_argument(
        "--data-dir",
        help="Directory containing the benchmark dataset root. Defaults DATA_DIR env var, cfg.data_dir, <project_dir>/data.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print paths without transferring data.")
    parser.add_argument("--method", help="Only process configs for a specific method (e.g. coin, ppcl, single_one).")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("push", help="Upload local datasets to the hub.")

    pull_parser = sub.add_parser("pull", help="Download datasets from the hub.")
    pull_parser.add_argument("--overwrite", action="store_true", help="Re-download even if the local path exists.")

    args = parser.parse_args()

    if args.command == "push":
        push(args.repo_id, args.data_dir, args.dry_run, args.method)
    else:
        pull(args.repo_id, args.data_dir, args.dry_run, args.overwrite, args.method)
