import os
import sys
from typing import Any

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from omegaconf import DictConfig
from print_on_steroids import logger
from promptsource.templates import DatasetTemplates
from torchtune import config
from tqdm import tqdm

from src.data.dataset_definition import DATASETS
from src.data.utils import get_individual_dataset_paths, read_properties
from src.train.models import merge_model_config

# Prompt source expects "samsum" instead of the hf dataset id "knkarthick/samsum" (see download_data.py).
PROMPTSOURCE_ID_OVERRIDES = {"knkarthick/samsum": "samsum"}

# (task, [(display_name, hf_dataset_id, subset), ...]) for the train split, in the desired table order.
# Mirrors the paper table (tab:train_datasets). Each dataset appears once per split here, so hf_split
# disambiguation (needed for e.g. anli's three test rounds, see TEST_TABLE_LAYOUT) is not required.
TRAIN_TABLE_LAYOUT: list[tuple[str, list[tuple[str, str, str | None]]]] = [
    (
        "Paraphrase",
        [
            ("GLUE (MRPC)", "glue", "mrpc"),
            ("GLUE (QQP)", "glue", "qqp"),
            ("PAWS", "paws", "labeled_final"),
        ],
    ),
    (
        "Extractive QA",
        [
            ("HotpotQA", "kilt_tasks", "hotpotqa"),
            ("TriviaQA", "trivia_qa", "unfiltered"),
            ("WebQuestions", "web_questions", None),
            ("WikiQA", "wiki_qa", None),
            ("AdvQA (BiDAF)", "adversarial_qa", "dbidaf"),
            ("AdvQA (BERT)", "adversarial_qa", "dbert"),
            ("AdvQA (RoBERTa)", "adversarial_qa", "droberta"),
            ("DuoRC (Self)", "duorc", "SelfRC"),
            ("DuoRC (Paraphrase)", "duorc", "ParaphraseRC"),
            ("ROPES", "ropes", None),
            ("SQuAD v2", "squad_v2", None),
            ("SuperGLUE (ReCoRD)", "super_glue", "record"),
            ("Quoref", "quoref", None),
            ("CoQA", "Zaid/coqa_expanded", None),
        ],
    ),
    (
        "MC QA",
        [
            ("ARC-Challenge", "ai2_arc", "ARC-Challenge"),
            ("ARC-Easy", "ai2_arc", "ARC-Easy"),
            ("CoS-E", "cos_e", "v1.11"),
            ("CosmosQA", "cosmos_qa", None),
            ("DREAM", "dream", None),
            ("OpenBookQA", "openbookqa", "main"),
            ("PIQA", "piqa", None),
            ("QASC", "qasc", None),
            ("QuAIL", "quail", None),
            ("QuaRel", "quarel", None),
            ("QuaRTz", "quartz", None),
            ("RACE (High)", "race", "high"),
            ("RACE (Middle)", "race", "middle"),
            ("SciQ", "sciq", None),
            ("SuperGLUE (BoolQ)", "super_glue", "boolq"),
            ("SuperGLUE (MultiRC)", "super_glue", "multirc"),
            ("WIQA", "wiqa", None),
        ],
    ),
    (
        "Sentiment",
        [
            ("Amazon Polarity", "amazon_polarity", None),
            ("App Reviews", "app_reviews", None),
            ("IMDB", "imdb", None),
            ("Rotten Tomatoes", "rotten_tomatoes", None),
            ("Yelp Reviews", "yelp_review_full", None),
        ],
    ),
    (
        "Summarization",
        [
            ("CommonGen", "common_gen", None),
            ("CNN/DailyMail", "cnn_dailymail", "3.0.0"),
            ("SciTLDR", "scitldr", "Abstract"),
            ("MultiNews", "multi_news", None),
            ("SAMSum", "knkarthick/samsum", None),
            ("XSum", "xsum", None),
        ],
    ),
    (
        "Topic Classification",
        [
            ("AG News", "ag_news", None),
            ("DBpedia", "dbpedia_14", None),
            ("TREC", "trec", None),
        ],
    ),
]

# Same layout idea as TRAIN_TABLE_LAYOUT, but for the zero-shot test split.
# anli reuses the same (dataset_id, subset) across rounds, so rows are disambiguated by hf_split.
TEST_TABLE_LAYOUT: list[tuple[str, list[tuple[str, str, str | None, str]]]] = [
    (
        "NLI",
        [
            ("SuperGLUE (CB)", "super_glue", "cb", "validation"),
            ("SuperGLUE (RTE)", "super_glue", "rte", "validation"),
            ("ANLI (R1)", "anli", None, "test_r1"),
            ("ANLI (R2)", "anli", None, "test_r2"),
            ("ANLI (R3)", "anli", None, "test_r3"),
        ],
    ),
    (
        "WSD / Coref",
        [
            ("SuperGLUE (WiC)", "super_glue", "wic", "validation"),
            ("SuperGLUE (WSC)", "super_glue", "wsc.fixed", "validation"),
        ],
    ),
    (
        "Commonsense",
        [
            ("WinoGrande", "winogrande", "winogrande_xl", "test"),
            ("SuperGLUE (COPA)", "super_glue", "copa", "validation"),
            ("StoryCloze", "story_cloze", "2016", "test"),
            ("HellaSwag", "hellaswag", None, "test"),
        ],
    ),
]


def get_batch_sizes(cfg: DictConfig) -> dict[str, int]:
    return {
        "train": int(cfg.train_batch_size),
        "validation": int(cfg.val_batch_size),
        "test": int(cfg.test_batch_size),
    }


def get_raw_template_count(hf_dataset_id: str, subset: str | None) -> int:
    """Number of promptsource templates before any manual/automatic filtering."""
    template_dataset_id = PROMPTSOURCE_ID_OVERRIDES.get(hf_dataset_id, hf_dataset_id)
    name = template_dataset_id if not subset else f"{template_dataset_id}/{subset}"
    return len(DatasetTemplates(name).templates)


def collect_dataset_stats(cfg: DictConfig, split: str, limit: int) -> list[dict[str, Any]]:
    batch_sizes = get_batch_sizes(cfg)
    data_args = {
        "batch_size": batch_sizes[split],
        "limit": limit,
        "template_mode": cfg.template_mode,
        "batch_mode": cfg.batch_mode,
    }
    tokenizer_name = cfg.tokenizer._component_.split(".")[-1]
    data_location = os.path.join(cfg.project_dir, "data")
    records: list[dict[str, Any]] = []

    for hf_dataset_id, subset, hf_split, _is_old_dataset in tqdm(
        DATASETS[cfg.individual_dataset_list][split], desc=f"Collecting stats for {split}"
    ):
        properties_path = get_individual_dataset_paths(
            data_location, hf_dataset_id, subset, hf_split, tokenizer_name, data_args=data_args
        )

        try:
            properties = read_properties(properties_path["properties"])
        except FileNotFoundError:
            logger.warning(
                f"No properties file found for dataset {hf_dataset_id} with subset"
                f" {subset} and split {hf_split} at {properties_path['properties']}. Skipping."
            )
            continue

        try:
            num_filtered_templates = int(properties["raw"]["num_templates"])
            num_samples = int(properties["raw"]["num_samples"])
            num_majority_templates = int(properties["raw"].get("num_majority_templates", 0))
        except KeyError:
            logger.warning(
                f"No properties found for dataset {hf_dataset_id} with subset {subset} and split {hf_split}. Skipping."
            )
            continue

        try:
            num_raw_templates = get_raw_template_count(hf_dataset_id, subset)
        except Exception as e:
            logger.warning(f"Could not load promptsource templates for {hf_dataset_id}/{subset}: {e}")
            num_raw_templates = num_filtered_templates

        records.append(
            {
                "dataset_id": hf_dataset_id,
                "subset": subset,
                "hf_split": hf_split,
                "num_raw_templates": num_raw_templates,
                "num_filtered_templates": num_filtered_templates,
                "num_majority_templates": num_majority_templates,
                "num_samples": num_samples,
            }
        )

    return records


def print_split_table(split: str, records: list[dict[str, Any]]) -> None:
    col_name = "Dataset (id / subset / split)"
    col_samples = "Samples"
    col_templates = "Templates"
    col_filtered = "Filtered"
    col_majority = "Majority"

    rows = []
    for r in records:
        name = f"{r['dataset_id']} / {r['subset']} / {r['hf_split']}"
        rows.append(
            (
                name,
                r["num_samples"],
                r["num_raw_templates"],
                r["num_filtered_templates"],
                r["num_majority_templates"],
            )
        )

    name_w = max([len(col_name)] + [len(row[0]) for row in rows])
    samples_w = max([len(col_samples)] + [len(f"{row[1]:,}") for row in rows])
    templates_w = max([len(col_templates)] + [len(f"{row[2]:,}") for row in rows])
    filtered_w = max([len(col_filtered)] + [len(f"{row[3]:,}") for row in rows])
    majority_w = max([len(col_majority)] + [len(f"{row[4]:,}") for row in rows])

    sep = (
        f"+{'-' * (name_w + 2)}+{'-' * (samples_w + 2)}+{'-' * (templates_w + 2)}"
        f"+{'-' * (filtered_w + 2)}+{'-' * (majority_w + 2)}+"
    )
    header = (
        f"| {col_name:<{name_w}} | {col_samples:>{samples_w}} | {col_templates:>{templates_w}}"
        f" | {col_filtered:>{filtered_w}} | {col_majority:>{majority_w}} |"
    )

    print(f"\n{'=' * len(sep)}")
    print(f"  Split: {split}  ({len(records)} datasets)")
    print("=" * len(sep))
    print(sep)
    print(header)
    print(sep)
    for name, samples, templates, filtered, majority in rows:
        print(
            f"| {name:<{name_w}} | {samples:>{samples_w},} | {templates:>{templates_w},}"
            f" | {filtered:>{filtered_w},} | {majority:>{majority_w},} |"
        )
    print(sep)

    total_samples = sum(r["num_samples"] for r in records)
    min_templates = min(r["num_raw_templates"] for r in records) if records else 0
    min_filtered = min(r["num_filtered_templates"] for r in records) if records else 0
    min_majority = min(r["num_majority_templates"] for r in records) if records else 0
    print(
        f"| {'MIN':<{name_w}} | {total_samples:>{samples_w},} | {min_templates:>{templates_w},}"
        f" | {min_filtered:>{filtered_w},} | {min_majority:>{majority_w},} |"
    )
    print(sep)


def _escape_latex(text: str) -> str:
    return text.replace("&", "\\&")


def build_grouped_latex_table(
    records: list[dict[str, Any]],
    layout: list[tuple[str, list[tuple]]],
    caption_lines: list[str],
    label: str,
) -> str:
    """Booktabs LaTeX table grouped by task. `layout` rows are either (display_name, dataset_id, subset)
    or (display_name, dataset_id, subset, hf_split) when hf_split disambiguation is needed (e.g. anli)."""
    by_key: dict[tuple, dict[str, Any]] = {}
    for r in records:
        by_key[(r["dataset_id"], r["subset"], r["hf_split"])] = r
        by_key.setdefault((r["dataset_id"], r["subset"]), r)

    lines: list[str] = []
    lines.append("\\begin{table*}[t]")
    lines.append("  \\centering")
    lines.append("  \\small")
    lines.append("  \\caption{%")
    lines.extend(f"    {line}" for line in caption_lines)
    lines.append(f"  }}\\label{{{label}}}")
    lines.append("  \\begin{tabular}{@{}llrrrr@{}}")
    lines.append("    \\toprule")
    lines.append(
        "    \\textbf{Task} & \\textbf{Dataset} & \\textbf{Samples} & \\textbf{Templates}"
        " & \\textbf{Filtered} & \\textbf{Majority}\\\\"
    )
    lines.append("    \\midrule")

    total_samples = 0
    n_datasets = 0
    for task, datasets in layout:
        lines.append(f"  % ── {task} {'─' * max(1, 70 - len(task))}")
        for row_idx, row in enumerate(datasets):
            display_name, hf_dataset_id, subset = row[:3]
            hf_split = row[3] if len(row) > 3 else None
            key = (hf_dataset_id, subset, hf_split) if hf_split is not None else (hf_dataset_id, subset)
            r = by_key.get(key)
            if r is None:
                logger.warning(f"No stats found for {hf_dataset_id}/{subset}/{hf_split} ('{display_name}'); skipping row.")
                continue
            task_cell = task if row_idx == 0 else ""
            lines.append(
                f"  {task_cell:<18}& {_escape_latex(display_name):<22} & {r['num_samples']:>6,}"
                f" & {r['num_raw_templates']:>2} & {r['num_filtered_templates']:>2} & {r['num_majority_templates']:>2} \\\\"
            )
            total_samples += r["num_samples"]
            n_datasets += 1
        lines.append("  \\midrule")

    lines.append("  % ── Totals ──────────────────────────────────────────────────────────────")
    lines.append(
        f"  \\multicolumn{{2}}{{@{{}}l}}{{\\textbf{{Total ({n_datasets} datasets)}}}}"
        f" & \\textbf{{{total_samples:,}}} & & & \\\\"
    )
    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def build_train_latex_table(records: list[dict[str, Any]]) -> str:
    caption_lines = [
        f"The {len(records)} training datasets grouped by task type.",
        "\\emph{Templates} is the total number of PromptSource templates per dataset;",
        "\\emph{Filtered} is the count after removing manually identified off-task templates;",
        "\\emph{Majority} is the subset whose template applies to most examples.%",
    ]
    return build_grouped_latex_table(records, TRAIN_TABLE_LAYOUT, caption_lines, "tab:train_datasets")


def build_test_latex_table(records: list[dict[str, Any]]) -> str:
    caption_lines = [
        f"The {len(records)} zero-shot evaluation datasets grouped by task type.",
        "Column definitions are the same as in Table~\\autoref{tab:train_datasets}.",
        "For datasets without public test labels we use the official validation split.%",
    ]
    return build_grouped_latex_table(records, TEST_TABLE_LAYOUT, caption_lines, "tab:test_datasets")


LATEX_TABLE_BUILDERS = {
    "train": (build_train_latex_table, "latex_table_path"),
    "test": (build_test_latex_table, "test_latex_table_path"),
}


def find_notable_datasets(cfg: DictConfig) -> None:
    limit_samples_per_dataset_split = {
        "train": cfg.limit_samples_per_dataset_split[0],
        "validation": cfg.limit_samples_per_dataset_split[1],
        "test": cfg.limit_samples_per_dataset_split[2],
    }

    for split in cfg.splits:
        limit = limit_samples_per_dataset_split.get(split, None)
        records = collect_dataset_stats(cfg, split, limit)
        print_split_table(split, records)

        builder_info = LATEX_TABLE_BUILDERS.get(split)
        if builder_info is not None:
            build_fn, cfg_key = builder_info
            out_path = cfg.get(cfg_key)
            if out_path:
                latex = build_fn(records)
                with open(out_path, "w") as f:
                    f.write(latex)
                logger.info(f"Saved LaTeX table to {out_path}")


@config.parse
def recipe_main(cfg: DictConfig) -> None:
    assert (
        cfg.get("model_name") is not None
    ), "model_name must be specified in the config to merge model-specific configurations."

    cfg = merge_model_config(cfg)
    config.log_config(recipe_name="DataPreparation", cfg=cfg)
    find_notable_datasets(cfg)


if __name__ == "__main__":
    sys.exit(recipe_main())  # type: ignore
