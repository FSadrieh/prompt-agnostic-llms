"""
Convert a compare_runs.py markdown table into a MODEL_DATA entry for build_paper_plot.py.

Usage:
    python table_to_plot_data.py results/Qwen-1B.md --model Qwen-1B --baseline Qwen-1B_single_one

Output: prints a Python snippet ready to paste into MODEL_DATA in build_paper_plot.py.
Bold cells (**value**) are interpreted as membership in the statistically best group.
"""

import argparse
import re
import sys
from pathlib import Path


def _parse_cell(cell: str) -> tuple[float, bool]:
    """Return (value, is_bold) from a table cell like '**0.4762**' or '0.4218'."""
    s = cell.strip()
    bold = s.startswith("**")
    return float(re.sub(r"\*+", "", s)), bold


def _parse_table(md_path: Path) -> list[dict]:
    headers = None
    rows = []
    for line in md_path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if headers is None:
            headers = cells
            continue
        if all(re.fullmatch(r"-+", c) for c in cells if c):
            continue
        rows.append(dict(zip(headers, cells)))
    return rows


def _to_entry(row: dict, label: str) -> dict:
    avg, sig_avg = _parse_cell(row["avg"])
    best, sig_best = _parse_cell(row["best template"])
    worst, sig_worst = _parse_cell(row["worst template"])
    return dict(label=label, avg=avg, best=best, worst=worst, sig_avg=sig_avg, sig_best=sig_best, sig_worst=sig_worst)


def _fmt_entry(e: dict) -> str:
    return (
        f'    {{"label": "{e["label"]}",\n'
        f'     "avg": {e["avg"]}, "best": {e["best"]}, "worst": {e["worst"]},\n'
        f'     "sig_avg": {e["sig_avg"]}, "sig_best": {e["sig_best"]}, "sig_worst": {e["sig_worst"]}}}'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path, help="Path to the markdown table from compare_runs.py.")
    parser.add_argument("--model", required=True, help="Model name used as the dict key.")
    parser.add_argument("--baseline", required=True, help="Run name of the baseline row.")
    args = parser.parse_args()

    rows = _parse_table(args.table)
    if not rows:
        print("Error: no rows parsed from table.", file=sys.stderr)
        sys.exit(1)

    prefix = args.model + "_"

    def label(run_name: str) -> str:
        return run_name.removeprefix(prefix)

    baseline_row = next((r for r in rows if r["Run"] == args.baseline), None)
    if baseline_row is None:
        print(f"Error: baseline run '{args.baseline}' not found. Available: {[r['Run'] for r in rows]}", file=sys.stderr)
        sys.exit(1)

    method_rows = [r for r in rows if r["Run"] != args.baseline]

    baseline_entry = _to_entry(baseline_row, f"{label(args.baseline)} (baseline)")
    method_entries = [_to_entry(r, label(r["Run"])) for r in method_rows]

    print(f'    "{args.model}": {{')
    print('        "baseline": {')
    print(f'            "label": "{baseline_entry["label"]}",')
    print(f'            "avg": {baseline_entry["avg"]}, "best": {baseline_entry["best"]}, "worst": {baseline_entry["worst"]},')
    print(
        f'            "sig_avg": {baseline_entry["sig_avg"]}, "sig_best": {baseline_entry["sig_best"]}, "sig_worst": {baseline_entry["sig_worst"]},'  # noqa: E501
    )
    print("        },")
    print('        "methods": [')
    for i, e in enumerate(method_entries):
        comma = "," if i < len(method_entries) - 1 else ""
        print(f'            {{"label": "{e["label"]}",')
        print(f'             "avg": {e["avg"]}, "best": {e["best"]}, "worst": {e["worst"]},')
        print(f'             "sig_avg": {e["sig_avg"]}, "sig_best": {e["sig_best"]}, "sig_worst": {e["sig_worst"]}}}{comma}')
    print("        ],")
    print("    },")


if __name__ == "__main__":
    main()
