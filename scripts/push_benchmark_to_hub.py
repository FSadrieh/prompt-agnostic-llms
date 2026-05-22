"""Push benchmark datasets to a private HuggingFace repo.

Each directory is pushed as its own config named <split>_<tokenizer>_<variant>
(e.g. train_llama3_batched, test_qwen3_batched) with a single split "train".
This avoids HF's cross-split feature-schema validation, since test and train
splits have different columns (test has generation_label and prompt).

Load example:
    load_dataset("frederic-sadrieh/pal-benchmark", "train_llama3_batched")
"""

import argparse
from pathlib import Path

import yaml
from datasets import load_from_disk

_cfg = yaml.safe_load((Path(__file__).parent.parent / "cfgs" / "base_config.yaml").read_text())
BASE = Path(_cfg["project_dir"]) / "data" / _cfg["dataset_name"]

# (split, tokenizer_dir, variant_dir, ...) → (config_name, hf_split, local_path)
DATASETS = [
    ("test", "llama3_tokenizer", "batched", "full/32/filtered/all"),
    ("test", "qwen3_tokenizer", "batched", "full/32/filtered/all"),
    ("train", "llama3_tokenizer", "batched", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "coin", "10240/64/filtered/majority"),
    ("train", "llama3_tokenizer", "ppcl", "10240/64/filtered/majority"),
    ("train", "llama3_tokenizer", "single_all_random", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "single_all_templates_per_batch", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "single_one", "10240/64/filtered/all"),
    ("train", "llama3_tokenizer", "single_one_template_per_batch", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "batched", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "coin", "10240/64/filtered/majority"),
    ("train", "qwen3_tokenizer", "ppcl", "10240/64/filtered/majority"),
    ("train", "qwen3_tokenizer", "single_all_random", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "single_all_templates_per_batch", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "single_one", "10240/64/filtered/all"),
    ("train", "qwen3_tokenizer", "single_one_template_per_batch", "10240/64/filtered/all"),
    ("validation", "llama3_tokenizer", "batched", "2048/32/filtered/all"),
    ("validation", "qwen3_tokenizer", "batched", "2048/32/filtered/all"),
]


def tokenizer_prefix(tokenizer_dir: str) -> str:
    return tokenizer_dir.replace("_tokenizer", "")


def main(repo_id: str, dry_run: bool) -> None:
    for hf_split, tokenizer_dir, variant, suffix in DATASETS:
        local_path = BASE / hf_split / tokenizer_dir / variant / suffix
        # Include the split in the config name so HF never compares schemas
        # across splits (test has extra generation_label / prompt columns).
        config_name = f"{hf_split}_{tokenizer_prefix(tokenizer_dir)}_{variant}"

        print(f"{config_name}  ←  {local_path}")

        if not local_path.exists():
            print("  SKIP: path does not exist")
            continue

        if dry_run:
            continue

        ds = load_from_disk(str(local_path))
        ds.push_to_hub(
            repo_id,
            config_name=config_name,
            split="train",  # each config has exactly one split
            private=True,
        )
        print(f"  pushed {len(ds)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="frederic-sadrieh/pal-benchmark")
    parser.add_argument("--dry-run", action="store_true", help="print paths without pushing")
    args = parser.parse_args()
    main(args.repo_id, args.dry_run)
