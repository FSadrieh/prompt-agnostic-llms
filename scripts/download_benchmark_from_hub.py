"""Download benchmark datasets from HuggingFace and restore the local directory layout.

Mirrors push_benchmark_to_hub.py: each config <split>_<tokenizer>_<variant>
is saved back to BASE/<split>/<tokenizer>_tokenizer/<variant>/<suffix>.
"""

import argparse
import os
from pathlib import Path

import yaml
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
_cfg = yaml.safe_load((REPO_ROOT / "cfgs" / "base_config.yaml").read_text())

DATASETS = [
    # ("test", "llama3_tokenizer", "batched", "full/32/filtered/all"),
    # ("test", "qwen3_tokenizer", "batched", "full/32/filtered/all"),
    # ("train", "llama3_tokenizer", "batched", "10240/64/filtered/all"),
    # ("train", "llama3_tokenizer", "coin", "10240/64/filtered/majority"),
    # ("train", "llama3_tokenizer", "ppcl", "10240/64/filtered/majority"),
    # ("train", "llama3_tokenizer", "single_all_random", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "single_all_random", "10240/64/filtered/majority"),
    # ("train", "llama3_tokenizer", "single_all_templates_per_batch", "10240/64/filtered/all"),
    # ("train", "llama3_tokenizer", "single_one", "10240/64/filtered/all"),
    # ("train", "llama3_tokenizer", "single_one_template_per_batch", "10240/64/filtered/all"),
    # ("train", "qwen3_tokenizer", "batched", "10240/64/filtered/all"),
    # ("train", "qwen3_tokenizer", "coin", "10240/64/filtered/majority"),
    # ("train", "qwen3_tokenizer", "ppcl", "10240/64/filtered/majority"),
    # ("train", "qwen3_tokenizer", "single_all_random", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "single_all_random", "10240/64/filtered/majority"),
    # ("train", "qwen3_tokenizer", "single_all_templates_per_batch", "10240/64/filtered/all"),
    # ("train", "qwen3_tokenizer", "single_one", "10240/64/filtered/all"),
    # ("train", "qwen3_tokenizer", "single_one_template_per_batch", "10240/64/filtered/all"),
    # ("validation", "llama3_tokenizer", "batched", "2048/32/filtered/all"),
    # ("validation", "qwen3_tokenizer", "batched", "2048/32/filtered/all"),
]


def tokenizer_prefix(tokenizer_dir: str) -> str:
    return tokenizer_dir.replace("_tokenizer", "")


def resolve_data_dir(data_dir: str | None) -> Path:
    configured_project_dir = Path(_cfg["project_dir"])
    if not configured_project_dir.is_absolute():
        configured_project_dir = (REPO_ROOT / configured_project_dir).resolve()

    candidate = data_dir or os.environ.get("DATA_DIR") or _cfg.get("data_dir")
    if candidate:
        candidate_path = Path(candidate)
        return candidate_path if candidate_path.is_absolute() else (configured_project_dir / candidate_path).resolve()

    return configured_project_dir / "data"


def main(repo_id: str, data_dir: str | None, dry_run: bool, overwrite: bool, method: str | None) -> None:
    base = resolve_data_dir(data_dir) / _cfg["dataset_name"]
    for hf_split, tokenizer_dir, variant, suffix in DATASETS:
        if method and method != variant:
            continue

        if variant == "single_all_random":
            config_name = f"{hf_split}_{tokenizer_prefix(tokenizer_dir)}_{variant}_{suffix.replace('/', '_')}"
        else:
            config_name = f"{hf_split}_{tokenizer_prefix(tokenizer_dir)}_{variant}"
        local_path = base / hf_split / tokenizer_dir / variant / suffix

        print(f"{config_name}  →  {local_path}")

        if local_path.exists() and not overwrite:
            print("  SKIP: already exists (use --overwrite to re-download)")
            continue

        if dry_run:
            continue

        ds = load_dataset(repo_id, config_name, split="train")
        local_path.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(str(local_path))
        print(f"  saved {len(ds)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="frederic-sadrieh/pal-benchmark")
    parser.add_argument(
        "--data-dir",
        help="Directory that contains the benchmark dataset root. Defaults to DATA_DIR, cfg.data_dir, or <project_dir>/data.",
    )
    parser.add_argument("--dry-run", action="store_true", help="print paths without downloading")
    parser.add_argument("--overwrite", action="store_true", help="re-download even if path exists")
    parser.add_argument("--method", help="Only download configs for a specific method (e.g. coin, ppcl, single_one, etc.)")
    args = parser.parse_args()
    main(args.repo_id, args.data_dir, args.dry_run, args.overwrite, args.method)
