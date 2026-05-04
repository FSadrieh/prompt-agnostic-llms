import os
import pickle
import subprocess

from datasets import Dataset, load_dataset
from print_on_steroids import logger
from promptsource.templates import DatasetTemplates, TemplateCollection

from src.data.utils import check_done, log_done, try_to_load_dataset


def get_dataset(
    individual_dataset_paths: dict[str, str],
    hf_dataset_id: str,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    override: bool,
    trl_mode: str | None,
    coin_mode: bool,
) -> tuple[Dataset | None, list[tuple[str, TemplateCollection]] | None, int | None, bool, bool]:
    """
    Try to load a dataset first from batched then tokenized cache, then from raw dataset cache,
    and finally download from the hub. For old datasets, loading from the hub may
    not work correctly, so we need to load it first with the old dataset version.
    Args:
        individual_dataset_paths (dict[str, str]): The paths for the individual dataset.
                    It contains the paths for the raw, tokenized and batched dataset.
        hf_dataset_id (str): The HuggingFace dataset ID.
        subset (str | None): The subset of the dataset, if applicable.
        hf_split (str): The split of the dataset on HuggingFace.
        is_old_dataset (bool): Whether to load the dataset with the old version of datasets.
        override (bool): Whether to override already prepared datasets.
    Returns:
        dataset (Dataset | None): The loaded dataset. Can be already tokenized or raw, depending on what is available.
        templates ( list[tuple[str, TemplateCollection]] | None): The templates for the dataset (majority templates first).
                    Only returned if the dataset was not already tokenized, otherwise None.
        majority_template_count ( int | None): The number of majority templates.
                    Only returned if the dataset was not already tokenized, otherwise None.
        already_batched (bool): Whether the loaded dataset was already batched.
        already_tokenized (bool): Whether the loaded dataset was already tokenized.
    """

    def remove_done_marker(path: str):
        logger.warning(f"Corrupted batched dataset at {path}.It has a DONE-marker but failed to load. Reprocessing...")
        for marker_name in ["DONE.json", "ERROR.json"]:
            marker_path = os.path.join(path, marker_name)
            if os.path.exists(marker_path):
                try:
                    os.remove(marker_path)
                except Exception as e:
                    logger.warning(f"Failed to remove {marker_name} marker at {path}: {e}")

    if trl_mode is None:
        if coin_mode:
            # Step 1: Try to load the coin batched dataset from disk
            if check_done(individual_dataset_paths["coin"]):
                batched_dataset = try_to_load_dataset(individual_dataset_paths["coin"], hf_split, f"Coin {hf_dataset_id}")
                if batched_dataset and not override:
                    return batched_dataset, None, None, True, True
                remove_done_marker(individual_dataset_paths["coin"])
        else:
            # Step 1: Try to load normally batched dataset from disk
            if check_done(individual_dataset_paths["batched"]):
                batched_dataset = try_to_load_dataset(individual_dataset_paths["batched"], hf_split, f"Batched {hf_dataset_id}")
                if batched_dataset and not override:
                    return batched_dataset, None, None, True, True
                remove_done_marker(individual_dataset_paths["batched"])

        # Step 2: Try to load tokenized dataset from disk
        if check_done(individual_dataset_paths["tokenized"]):
            tokenized_dataset = try_to_load_dataset(
                individual_dataset_paths["tokenized"],
                hf_split,
                f"Tokenized {hf_dataset_id}",
            )
            if tokenized_dataset and not override:
                return tokenized_dataset, None, None, False, True
            remove_done_marker(individual_dataset_paths["tokenized"])
    else:
        if check_done(individual_dataset_paths["trl"]):
            trl_dataset = try_to_load_dataset(
                individual_dataset_paths["trl"],
                hf_split,
                f"TRL {hf_dataset_id}",
            )
            if trl_dataset and not override:
                return trl_dataset, None, None, False, True
            remove_done_marker(individual_dataset_paths["trl"])

    # Step 2: Try to load raw dataset from centralized cache
    raw_dataset_path = individual_dataset_paths["raw"]

    # We also try to load the templates from the centralized cache
    templates_path = os.path.join(raw_dataset_path, "templates.pkl")
    if check_done(raw_dataset_path):
        raw_dataset = try_to_load_dataset(raw_dataset_path, hf_split, f"Raw {hf_dataset_id}")
        if not raw_dataset:
            remove_done_marker(raw_dataset_path)
        try:
            with open(templates_path, "rb") as f:
                template_info = pickle.load(f)
                templates = template_info["templates"]
                majority_template_count = template_info["majority_template_count"]
            logger.info(f"Loaded raw {hf_dataset_id} and templates from cache.")
            return raw_dataset, templates, majority_template_count, False, False
        except Exception as e:
            logger.info(f"Failed to load templates from cache: {e}")

    logger.info(f"Raw dataset for {hf_dataset_id} not found in cache. Downloading...")

    # Step 3: Download from the hub
    if hf_dataset_id == "story_cloze":
        raw_dataset = _handle_story_cloze(hf_split)
    else:
        try:
            raw_dataset = load_dataset(hf_dataset_id, subset, split=hf_split)
        except Exception as e:
            if is_old_dataset:
                raw_dataset = _load_old_dataset(hf_dataset_id, subset, hf_split)
            else:
                # If we do not have an old dataset then there is a real error in the first load attempt
                raise e
    logger.info(f"Downloaded {hf_dataset_id} dataset from the hub.")

    os.makedirs(raw_dataset_path, exist_ok=True)
    raw_dataset.save_to_disk(raw_dataset_path)
    log_done(raw_dataset_path)
    logger.info(f"Saved raw {hf_dataset_id} dataset to centralized cache at {raw_dataset_path}.")

    # Step 4: Find majority label templates and save them
    templates = DatasetTemplates(hf_dataset_id) if not subset else DatasetTemplates(f"{hf_dataset_id}/{subset}")
    templates, majority_template_count = _find_majority_label(raw_dataset, templates, hf_dataset_id)
    if majority_template_count < 2:
        logger.warning(f"Only {majority_template_count} templates found for dataset {hf_dataset_id}. Skipping dataset.")
        return None, None, None, False, False

    with open(templates_path, "wb") as f:
        pickle.dump(
            {
                "templates": templates,
                "majority_template_count": majority_template_count,
            },
            f,
        )
    logger.info(f"Saved templates for {hf_dataset_id} to {templates_path}.")

    return raw_dataset, templates, majority_template_count, False, False


def _load_old_dataset(hf_dataset_id: str, subset: str | None, hf_split: str) -> Dataset:
    """Loads the dataset with the old version of datasets."""
    # Old datasets need to be downloaded once into the cache with an older version of datasets
    # Then we can load them with the current version. If the normal load_dataset fails we try this workaround.
    logger.info(f"Loading old dataset {hf_dataset_id} before processing.")
    command = [
        "uv",
        "run",
        "--no-project",
        "--isolated",
        "--with",
        "datasets==3.6.0",
        "python",
        "-c",
        f"from datasets import load_dataset; load_dataset('{hf_dataset_id}', {f"'{subset}'" if subset else None}, trust_remote_code=True)",  # noqa: E501
    ]
    # Pass through HuggingFace cache environment variables to avoid filling /tmp
    env = os.environ.copy()
    env.setdefault("TMPDIR", env.get("HF_HOME", "/tmp"))
    logger.info(f"Using TMPDIR={env['TMPDIR']} for old dataset loading.")

    try:
        subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to load old dataset {hf_dataset_id}. Error:\n{e.stderr}")
        raise e
    return load_dataset(hf_dataset_id, subset, split=hf_split)


def _handle_story_cloze(hf_split: str) -> Dataset:
    dataset = load_dataset(
        "csv",
        data_files={"test": "data/cloze_test_test__spring2016 - cloze_test_ALL_test.csv"},
    )[hf_split]
    return dataset.rename_columns(
        {
            "InputSentence1": "input_sentence_1",
            "InputSentence2": "input_sentence_2",
            "InputSentence3": "input_sentence_3",
            "InputSentence4": "input_sentence_4",
            "RandomFifthSentenceQuiz1": "sentence_quiz1",
            "RandomFifthSentenceQuiz2": "sentence_quiz2",
            "AnswerRightEnding": "answer_right_ending",
        }
    )


def _find_majority_label(
    dataset: Dataset, templates: TemplateCollection, hf_dataset_id: str
) -> tuple[list[tuple[str, TemplateCollection]], int]:
    """Finds the templates that expects the majority label for a given sample. We check the first 100 samples.
    We work with the assumption that if the labels are the same for the first 100 samples they are the same for all samples.
    We return a sorted list of ALL templates where the first k are the majority templates and the rest are the others.
    We also return k.
    """
    samples = dataset.select(range(min(100, len(dataset))))
    template_list = list(templates.templates.items())
    majority_templates = template_list
    bad_templates = []
    for sample in samples:
        if not majority_templates:
            return [], 0
        templates_by_label = {}
        for template_id, template in template_list:
            # We can skip bad templates directly
            if (template_id, template) in bad_templates:
                continue
            try:
                _, label = template.apply(sample)
                # If the label is empty or None the template is bad
                if label is None or label == "":
                    bad_templates.append((template_id, template))
                    continue
            except Exception:
                # If the template fails on the sample we consider it a bad template and skip it in the future
                bad_templates.append((template_id, template))
                continue
            # The other templates are not interesting for the majority label, but we need to check that they are not bad
            if (template_id, template) not in majority_templates:
                continue
            # Only for the templates that are still in the majority_templates we check the labels
            templates_by_label.setdefault(label, []).append((template_id, template))
        if not templates_by_label:
            return [], 0
        majority_label = max(templates_by_label, key=lambda k: len(templates_by_label[k]))
        majority_templates = templates_by_label.pop(majority_label)

    logger.info(
        f"Selected {len(majority_templates)} of {len(templates.templates)} as majority templates "
        f"for dataset {hf_dataset_id}. {len(bad_templates)} templates dont work"
    )
    # For logging purpose we return the first sample with a majority template applied
    majority_example = majority_templates[0][1].apply(samples[0])
    logger.info(f'A majority template gives: "{majority_example[0]}" -> "{majority_example[1]}"')

    other_templates = list(set(template_list) - set(majority_templates) - set(bad_templates))

    return majority_templates + other_templates, len(majority_templates)
