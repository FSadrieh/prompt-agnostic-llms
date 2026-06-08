import os
import pickle
import subprocess
import urllib.request
from collections import defaultdict

from datasets import Dataset, load_dataset
from print_on_steroids import logger
from promptsource.templates import DatasetTemplates, TemplateCollection
from tqdm import tqdm

from src.data.utils import check_done, log_done, try_to_load_dataset

STORY_CLOZE_FILES = {
    "2016": {
        "validation": "cloze_test_val__spring2016 - cloze_test_ALL_val.csv",
        "test": "cloze_test_test__spring2016 - cloze_test_ALL_test.csv",
    },
    "2018": {
        "validation": "cloze_test_val__winter2018-cloze_test_ALL_val - 1 - 1.csv",
    },
}

STORY_CLOZE_DOWNLOAD_URLS = {
    "2016": {
        "validation": "https://raw.githubusercontent.com/mcreng/nlu-story/master/eval_stories.csv",
        "test": "https://raw.githubusercontent.com/mcreng/nlu-story/master/cloze_test_test__spring2016%20-%20cloze_test_ALL_test.csv",
    },
}


def get_dataset(
    individual_dataset_paths: dict[str, str],
    hf_dataset_id: str,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    overwrite: bool,
    seed: int,
    data_args: dict,
    removed_uuids: set[str] = frozenset(),
    is_test: bool = False,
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
        overwrite (bool): Whether to overwrite already prepared datasets.
    Returns:
        dataset (Dataset | None): The loaded dataset. Can be already tokenized or raw, depending on what is available.
        templates ( list[tuple[str, TemplateCollection]] | None): The templates for the dataset (majority templates first).
                    Only returned if the dataset was not already tokenized, otherwise None.
        majority_template_count ( int | None): The number of majority templates.
                    Only returned if the dataset was not already tokenized, otherwise None.
        already_batched (bool): Whether the loaded dataset was already batched.
        already_tokenized (bool): Whether the loaded dataset was already tokenized.
    """
    batched_dataset = load(individual_dataset_paths["batched"], hf_dataset_id, hf_split, overwrite)
    if batched_dataset is not None:
        return batched_dataset, None, None, True, True

    tokenized_dataset = load(individual_dataset_paths["tokenized"], hf_dataset_id, hf_split, overwrite)
    if tokenized_dataset is not None:
        return tokenized_dataset, None, None, False, True

    return load_raw_dataset(
        individual_dataset_paths["raw"],
        hf_dataset_id,
        subset,
        hf_split,
        is_old_dataset,
        seed,
        data_args["limit"],
        removed_uuids,
        is_test,
    )


def load(path: str, hf_dataset_id: str, hf_split: str, overwrite: bool) -> Dataset | None:
    if check_done(path):
        batched_dataset = try_to_load_dataset(path, hf_split, f"{hf_dataset_id}")
        if batched_dataset and not overwrite:
            return batched_dataset
        remove_done_marker(path)
    return None


def load_raw_dataset(
    raw_dataset_path: str,
    hf_dataset_id: str,
    subset: str | None,
    hf_split: str,
    is_old_dataset: bool,
    seed: int,
    limit: int | None,
    removed_uuids: set[str] = frozenset(),
    is_test: bool = False,
) -> tuple[Dataset | None, list[tuple[str, TemplateCollection]] | None, int | None, bool, bool]:
    # Step 1:  Try to load raw dataset and templates from the centralized cache
    raw_dataset = None
    templates_path = os.path.join(raw_dataset_path, "templates.pkl")
    if check_done(raw_dataset_path):
        raw_dataset = try_to_load_dataset(raw_dataset_path, hf_split, f"Raw {hf_dataset_id}")
        if raw_dataset is None:
            remove_done_marker(raw_dataset_path)
        else:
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

    # Step 2: Download from the hub
    if raw_dataset is None:
        if hf_dataset_id == "story_cloze":
            raw_dataset = _handle_story_cloze(raw_dataset_path, subset, hf_split)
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
    # Step 3: Limit the size of the dataset
    raw_dataset = raw_dataset.shuffle(seed=seed)
    raw_dataset = limit_samples(raw_dataset, limit)

    # Step 4: Find majority label templates and save them
    # Prompt source expects samsum instead of the hf dataset id
    template_dataset_id = hf_dataset_id if hf_dataset_id != "knkarthick/samsum" else "samsum"
    templates = DatasetTemplates(template_dataset_id) if not subset else DatasetTemplates(f"{template_dataset_id}/{subset}")
    templates, majority_template_count, bad_samples = _find_majority_label(
        raw_dataset, templates, hf_dataset_id, removed_uuids, is_test
    )
    if bad_samples:
        raw_dataset = raw_dataset.select([i for i in range(len(raw_dataset)) if i not in bad_samples])
        logger.warning(
            f"Filtered out {len(bad_samples)} samples that could not be processed by any template for dataset {hf_dataset_id}."
        )

    # Step 5: Save everything
    raw_dataset.save_to_disk(raw_dataset_path)
    log_done(raw_dataset_path)
    logger.info(f"Saved raw {hf_dataset_id} dataset to centralized cache at {raw_dataset_path}.")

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


def _story_cloze_manual_dirs(raw_dataset_path: str) -> list[str]:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cwd = os.getcwd()
    raw_dataset_path = os.path.abspath(raw_dataset_path)

    candidate_dirs = [
        os.environ.get("STORY_CLOZE_DIR"),
        os.environ.get("STORY_CLOZE_DATA_DIR"),
        os.environ.get("HF_DATASETS_MANUAL_DIR"),
        os.path.join(cwd, "data"),
        cwd,
        os.path.join(repo_root, "data"),
        repo_root,
    ]

    marker = f"{os.sep}data{os.sep}individual_datasets{os.sep}"
    if marker in raw_dataset_path:
        project_data_dir = raw_dataset_path.split(marker, 1)[0] + f"{os.sep}data"
        candidate_dirs.extend([project_data_dir, os.path.dirname(project_data_dir)])

    seen = set()
    resolved_dirs = []
    for candidate_dir in candidate_dirs:
        if not candidate_dir:
            continue
        candidate_dir = os.path.abspath(os.path.expanduser(candidate_dir))
        if candidate_dir in seen:
            continue
        seen.add(candidate_dir)
        resolved_dirs.append(candidate_dir)
    return resolved_dirs


def _resolve_story_cloze_file(raw_dataset_path: str, subset: str | None, hf_split: str) -> str:
    config_name = subset or "2016"
    if config_name not in STORY_CLOZE_FILES:
        raise ValueError(f"Unsupported story_cloze subset '{config_name}'. Expected one of {sorted(STORY_CLOZE_FILES)}.")

    split_to_file = STORY_CLOZE_FILES[config_name]
    if hf_split not in split_to_file:
        raise ValueError(
            f"story_cloze subset '{config_name}' does not provide split '{hf_split}'. Splits: {sorted(split_to_file)}."
        )

    file_name = split_to_file[hf_split]
    searched_paths = []
    for manual_dir in _story_cloze_manual_dirs(raw_dataset_path):
        candidate_path = os.path.join(manual_dir, file_name)
        searched_paths.append(candidate_path)
        if os.path.isfile(candidate_path):
            return candidate_path

    auto_download_url = STORY_CLOZE_DOWNLOAD_URLS.get(config_name, {}).get(hf_split)
    if auto_download_url:
        download_dir = _story_cloze_manual_dirs(raw_dataset_path)[0]
        downloaded_path = _download_story_cloze_file(download_dir, file_name, auto_download_url)
        if os.path.isfile(downloaded_path):
            return downloaded_path

    searched_locations = "\n - ".join(searched_paths)
    raise FileNotFoundError(
        "story_cloze CSV auto-download was unavailable, and the expected file was not found locally.\n"
        f"Missing file: {file_name}\n"
        f"Automatic source attempted: {auto_download_url or 'none available for this split/config'}\n"
        "If auto-download is unavailable for your split/config, download Story Cloze from the official form: http://goo.gl/forms/aQz39sdDrO\n"
        "Then place the extracted CSVs in one of these directories or set STORY_CLOZE_DIR to the folder that contains them:\n"
        f" - {searched_locations}"
    )


def _download_story_cloze_file(download_dir: str, file_name: str, url: str) -> str:
    os.makedirs(download_dir, exist_ok=True)
    target_path = os.path.join(download_dir, file_name)
    tmp_path = f"{target_path}.tmp"
    logger.info(f"story_cloze file missing locally. Downloading {file_name} from {url} to {target_path}.")
    try:
        with urllib.request.urlopen(url) as response, open(tmp_path, "wb") as out_file:
            out_file.write(response.read())
        os.replace(tmp_path, target_path)
        logger.info(f"Downloaded story_cloze file to {target_path}.")
        return target_path
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _handle_story_cloze(raw_dataset_path: str, subset: str | None, hf_split: str) -> Dataset:
    file_path = _resolve_story_cloze_file(raw_dataset_path, subset, hf_split)
    dataset = load_dataset(
        "csv",
        data_files={hf_split: file_path},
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


def limit_samples(dataset: Dataset, limit: int | None) -> Dataset:
    # Limit the number of samples if specified in the config for more similar dataset lengths
    if limit is not None and limit > 0:
        dataset = dataset.select(
            range(
                min(
                    limit,
                    len(dataset),
                )
            )
        )
    return dataset


def remove_done_marker(path: str):
    logger.warning(f"Corrupted batched dataset at {path}. It has a DONE-marker but failed to load. Reprocessing...")
    for marker_name in ["DONE.json", "ERROR.json"]:
        marker_path = os.path.join(path, marker_name)
        if os.path.exists(marker_path):
            try:
                os.remove(marker_path)
            except Exception as e:
                logger.warning(f"Failed to remove {marker_name} marker at {path}: {e}")


def _find_majority_label(
    dataset: Dataset,
    templates: DatasetTemplates,
    hf_dataset_id: str,
    removed_uuids: set[str] = frozenset(),
    is_test: bool = False,
) -> tuple[list[tuple[str, object]], int, list[int]]:
    """Finds majority templates (those that agree on the same output for each sample) and bad templates/samples.

    Templates are excluded if they: fail on >10 samples, have no answer choices, or are in removed_uuids.
    A sample is "bad" if any surviving template fails on it and is removed from the dataset.
    After filtering, every (surviving template, valid sample) pair is guaranteed to have a label,
    which simplifies the majority search to a pure label-agreement check.

    Returns:
        - Sorted template list: majority templates first, then others (excluded templates omitted)
        - Count of majority templates
        - List of bad sample indices to remove from the dataset
    """
    template_list = list(templates.templates.items())
    n_templates_original = len(template_list)
    # We remove the filtered and no-answer-choice templates before evaluation
    no_choices_ids = {tid for tid, t in template_list if t.get_answer_choices_expr() is None} if is_test else set()
    removed_uuids_present = set(removed_uuids) & {tid for tid, _ in template_list}
    excluded_ids = no_choices_ids | removed_uuids_present
    template_list = [(tid, t) for tid, t in template_list if tid not in excluded_ids]
    n_samples = len(dataset)

    # Phase 1: evaluate every (template, sample) pair
    template_failures: dict[str, list[int]] = defaultdict(list)
    template_labels: dict[str, dict[int, str]] = defaultdict(dict)

    for idx, sample in tqdm(enumerate(dataset), desc=f"Evaluating templates for {hf_dataset_id}", total=n_samples):
        for template_id, template in template_list:
            try:
                _, label = template.apply(sample)
                if not label:
                    template_failures[template_id].append(idx)
                else:
                    template_labels[template_id][idx] = label
            except Exception:
                template_failures[template_id].append(idx)

    # Phase 2: drop templates that fail on >10 samples
    bad_template_ids = {tid for tid in template_failures if len(template_failures[tid]) > 10}
    excluded_ids = bad_template_ids | excluded_ids
    good_templates = [(tid, t) for tid, t in template_list if tid not in excluded_ids]

    if excluded_ids:
        logger.warning(
            f"From originally {n_templates_original} templates for {hf_dataset_id}, removed {len(excluded_ids)}: "
            f"{len(bad_template_ids)} failed on >10 samples, {len(no_choices_ids)} have no answer choices, "
            f"{len(removed_uuids_present)} annotated as bad. "
            f"Excluded template IDs: {excluded_ids}"
        )

    if not good_templates:
        logger.warning(f"No good templates found for {hf_dataset_id}.")
        return [], 0, list(range(n_samples))

    # Phase 3: remove any sample that fails on any good template
    good_template_ids = {tid for tid, _ in good_templates}
    bad_samples = [idx for idx in range(n_samples) if any(idx in template_failures[tid] for tid in good_template_ids)]
    valid_indices = sorted(set(range(n_samples)) - set(bad_samples))

    # Phase 4: greedy majority-template search
    # Every candidate template is guaranteed to have a label for every valid sample,
    # so we just group by label and keep the plurality group.
    majority_candidates = list(good_templates)

    for idx in valid_indices:
        if not majority_candidates:
            break

        label_groups: dict[str, list[tuple]] = defaultdict(list)
        for tid, t in majority_candidates:
            label_groups[template_labels[tid][idx]].append((tid, t))

        majority_label = max(label_groups, key=lambda k: len(label_groups[k]))
        majority_candidates = label_groups[majority_label]

    majority_templates = majority_candidates
    majority_ids = {tid for tid, _ in majority_templates}
    other_templates = [(tid, t) for tid, t in good_templates if tid not in majority_ids]

    logger.info(
        f"Selected {len(majority_templates)}/{len(template_list)} majority templates for {hf_dataset_id}. "
        f"{len(bad_samples)} bad samples to remove. "
        f"Majority template IDs: {majority_ids}"
    )

    if majority_templates and valid_indices:
        try:
            ex = majority_templates[0][1].apply(dataset[valid_indices[0]])
            logger.info(f'Majority template example: "{ex[0]}" -> "{ex[1]}"')
        except Exception:
            pass

    return majority_templates + other_templates, len(majority_templates), bad_samples
