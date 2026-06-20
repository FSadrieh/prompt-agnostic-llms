# Combines the cross-template robustness columns (JS divergence, hidden-state similarity margin)
# from the per-model comparison tables (results/comparisons/<metric>/<split>_majority/<model>.md,
# produced by compare_runs.py with template_mode=majority) into a single table across all models.
# Usage: python src/eval/build_cross_template_table.py --config cfgs/experiments.yaml [key=value ...]
from __future__ import annotations

import sys
from pathlib import Path

from omegaconf import DictConfig
from print_on_steroids import logger
from torchtune import config

from src.eval.get_results_for_run import PROJECT_DIR

CROSS_TEMPLATE_COLUMNS = ["js div (gen)", "js div (lm)", "hidden sim margin (gen)", "hidden sim margin (lm)"]


def _parse_markdown_table(path: Path) -> tuple[list[str], list[list[str]]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    return header, rows


@config.parse
def main(cfg: DictConfig) -> None:
    model_names: list[str] = list(cfg.model_names)
    metric: str = cfg.get("metric", "rougeL")
    split: str = cfg.get("split", "test")

    result_split = f"{split}_majority"
    headers = ["Run"] + CROSS_TEMPLATE_COLUMNS

    rows = []
    for model_name in model_names:
        table_path = Path(PROJECT_DIR) / "results" / "comparisons" / metric / result_split / f"{model_name}.md"
        if not table_path.exists():
            logger.warning(f"Skipping {model_name}: {table_path} not found")
            continue
        header, table_rows = _parse_markdown_table(table_path)
        col_idx = [header.index(h) for h in headers]
        rows.extend([row[i] for i in col_idx] for row in table_rows)

    output_path = Path(PROJECT_DIR) / "results" / "comparisons" / "cross_template" / f"{result_split}.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    table = "\n".join(lines)
    print(f"\n{table}")
    output_path.write_text(table, encoding="utf-8")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    sys.exit(main())
