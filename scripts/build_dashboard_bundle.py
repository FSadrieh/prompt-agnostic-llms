from __future__ import annotations

import argparse
import gzip
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from torchmetrics.text import ROUGEScore
from tqdm import tqdm

DEFAULT_DATASET_NAME = "/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/validation_trl_all"
DEFAULT_ARTIFACTS_ROOT = "/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts"
DEFAULT_OUTPUT_DIR = "dashboard_bundle"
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

ROUGE = ROUGEScore(rouge_keys=("rougeL",))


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


def _rouge_l_f1(prediction: str, label: str) -> float:
    ROUGE.reset()
    ROUGE.update(preds=prediction, target=label)
    return ROUGE.compute()["rougeL_fmeasure"].item()


def _compute_em(prediction: str, label: str) -> int:
    return int(prediction.lower() == label.lower())


def _extract_sample_fields(sample: dict[str, Any]) -> tuple[str, str, str, float | None, float | None]:
    prediction = _as_text(sample.get("response"))
    label = _as_text(sample.get("label"))
    prompt = _as_text(sample.get("prompt"))

    em_raw = sample.get("em")
    rouge_raw = sample.get("rougeL")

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
    for dataset, template_map in tqdm(payload.items()):
        if not isinstance(template_map, dict):
            continue
        for template, examples in template_map.items():
            for example_id, sample in _iter_examples(examples):
                if not isinstance(sample, dict):
                    continue

                prediction, label, prompt, em_raw, rouge_raw = _extract_sample_fields(sample)
                em = em_raw if em_raw is not None else _compute_em(prediction, label)
                rouge_l = rouge_raw if rouge_raw is not None else _rouge_l_f1(prediction, label)

                assert isinstance(prediction, str) and isinstance(label, str) and isinstance(prompt, str)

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
    run_name = run_name.replace("/", "_")
    if "step" in run_name:
        run_name = run_name.split("_step")[0]
    return run_name or file_path.stem


def _candidate_json_files(root_dir: str) -> list[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []

    candidates: list[Path] = []
    for pattern in ("**/test_prediction_data.json", "**/generation_results.json"):
        candidates.extend(root.glob(pattern))

    unique_sorted = sorted(set(p for p in candidates if p.is_file()))
    return [p for p in unique_sorted if "wandb" not in p.parts]


def _collect_rows(root_dir: str, max_files: int) -> tuple[list[dict[str, Any]], list[str]]:
    root = Path(root_dir)
    files = _candidate_json_files(root_dir)
    if max_files > 0:
        files = files[:max_files]

    deduped_rows: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    loaded_files: list[str] = []

    for json_file in files:
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError, TypeError):
            continue

        if not isinstance(payload, dict):
            continue

        run_name = _run_name_from_file(json_file, root)
        parsed_rows = _parse_prediction_payload(payload, run_name)
        if not parsed_rows:
            continue

        for row in parsed_rows:
            row_key = (row["run"], row["dataset"], row["template"], row["example_id"])
            deduped_rows[row_key] = row
        loaded_files.append(str(json_file))

    return list(deduped_rows.values()), loaded_files


def _write_jsonl_gz(rows: list[dict[str, Any]], target_file: Path) -> None:
    with gzip.open(target_file, "wt", encoding="utf-8") as f:
        for row in rows:
            ordered_row = {col: row.get(col, "") for col in TARGET_COLUMNS}
            f.write(json.dumps(ordered_row, ensure_ascii=True) + "\n")


def _write_manifest(rows: list[dict[str, Any]], loaded_files: list[str], artifacts_root: str, output_dir: Path) -> Path:
    runs = sorted({row["run"] for row in rows})
    datasets = sorted({row["dataset"] for row in rows})
    templates = sorted({row["template"] for row in rows})

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_artifacts_root": artifacts_root,
        "num_source_files": len(loaded_files),
        "num_examples": len(rows),
        "num_runs": len(runs),
        "num_datasets": len(datasets),
        "num_templates": len(templates),
        "columns": TARGET_COLUMNS,
        "source_files": loaded_files,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8")
    return manifest_path


def _write_readme(output_dir: Path) -> Path:
    readme = output_dir / "README.md"
    readme.write_text(
        "# Dashboard Bundle\n\n"
        "This folder is intended to be copied from HPC to your laptop for local Streamlit exploration.\n\n"
        "## Files\n"
        "- `dashboard_data.jsonl.gz`: tidy per-example data\n"
        "- `manifest.json`: bundle metadata and source file list\n"
        "- `dashboard_bundle.zip`: zip archive of this folder\n\n"
        "## Local usage\n"
        "1. Copy the folder (or zip) to your laptop.\n"
        "2. Run the dashboard: `streamlit run streamlit_dashboard.py`\n"
        "3. In sidebar, choose `Downloaded bundle` and set the path to this folder.\n",
        encoding="utf-8",
    )
    return readme


def _write_zip(output_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_dir.rglob("*")):
            if file_path == zip_path or file_path.is_dir():
                continue
            zf.write(file_path, arcname=file_path.relative_to(output_dir))


def build_bundle(artifacts_root: str, output_dir: str, max_files: int, write_zip: bool) -> None:
    rows, loaded_files = _collect_rows(root_dir=artifacts_root, max_files=max_files)
    if not rows:
        raise RuntimeError("No compatible examples found. Check artifacts root and file patterns.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data_file = output_path / "dashboard_data.jsonl.gz"
    _write_jsonl_gz(rows, data_file)
    _write_manifest(rows, loaded_files, artifacts_root, output_path)
    _write_readme(output_path)

    if write_zip:
        zip_path = output_path / "dashboard_bundle.zip"
        _write_zip(output_dir=output_path, zip_path=zip_path)

    print(f"Wrote bundle folder: {output_path}")
    print(f"Rows: {len(rows):,} | source files: {len(loaded_files):,}")
    print(f"Main data file: {data_file}")
    if write_zip:
        print(f"Zip archive: {output_path / 'dashboard_bundle.zip'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a portable dashboard bundle from generation JSON logs.")
    parser.add_argument(
        "--artifacts-root", default=DEFAULT_ARTIFACTS_ROOT, help="Root directory containing prediction JSON files."
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output folder for the bundle.")
    parser.add_argument("--max-files", type=int, default=0, help="Maximum number of source JSON files to parse (0 = all).")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating dashboard_bundle.zip.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_bundle(
        artifacts_root=args.artifacts_root,
        output_dir=args.output_dir,
        max_files=args.max_files,
        write_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
