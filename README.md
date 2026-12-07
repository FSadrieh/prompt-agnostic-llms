# Prompt-robust language models: which training strategies work?

Code for two papers on training language models to be robust to how a prompt is phrased. Models and results:
[huggingface.co/prompt-agnostic-language-models](https://huggingface.co/prompt-agnostic-language-models).

| | Paper | Models | Results |
|---|---|---|---|
| **EMNLP 2026** | Sadrieh & Štefánik, *Prompt-Robust Language Models: Which Training Strategies Work?*, Findings of EMNLP 2026. [Paper](https://aclanthology.org/2026.findings-emnlp.1900/) | [collection](https://huggingface.co/collections/prompt-agnostic-language-models/prompt-robust-language-models-emnlp-2026-6b16a9d5b89d22980ee984e7) (only some checkpoints were kept) | [`pal-results-emnlp2026`](https://huggingface.co/datasets/prompt-agnostic-language-models/pal-results-emnlp2026) |
| **Thesis** (extended version) | Sadrieh, *Prompt-agnostic Language Models*, master's thesis. [arXiv:2610.37683](https://arxiv.org/abs/2610.37683) | [collection](https://huggingface.co/collections/prompt-agnostic-language-models/prompt-agnostic-language-models-thesis-6aff33bce6a4d919b68490e8) | [`pal-results`](https://huggingface.co/datasets/prompt-agnostic-language-models/pal-results) |

The thesis adds Prompt-TIES and Prompt-DARE (gradient merging) and the template-count and template-choice ablations.
Both use the same code; they differ in which templates some methods train on (see
[Reproducing the papers](#reproducing-the-papers)).

## Set up

All experiments run in the `tune` conda environment (the Slurm scripts `conda activate tune`).

```shell
git clone https://github.com/FSadrieh/prompt-agnostic-llms.git
cd prompt-agnostic-llms
conda env create -f environment.yml   # creates the `tune` env
conda activate tune
```

<details>
<summary>Alternative: uv</summary>

```shell
uv venv
source .venv/bin/activate
uv sync
```
</details>

## Variables to change

All config variables are in `cfgs/base_config.yaml` for training and `cfgs/base_data_config.yaml` for data preparation.

If you want the data and artifacts to live in another folder, change `project_dir` (and optionally `data_dir`) in both.

The scripts use the short model names `Llama-1B`, `Llama-8B`, `Qwen-1B`, and `Qwen-8B` (defined in `src/train/models.py`). Each has an instruct variant that is selected with `instruct=True`.

## Download the models

```shell
tune download meta-llama/Llama-3.2-1B \
--output-dir <project_dir>/base_models/Llama-1B \
--hf-token <HF_TOKEN>
```

```shell
tune download meta-llama/Llama-3.1-8B \
--output-dir <project_dir>/base_models/Llama-8B \
--ignore-patterns "original/consolidated.00.pth" \
--hf-token <HF_TOKEN>
```

```shell
tune download Qwen/Qwen3-0.6B-Base \
--output-dir <project_dir>/base_models/Qwen-1B \
--hf-token <HF_TOKEN>
```

```shell
tune download Qwen/Qwen3-8B-Base \
--output-dir <project_dir>/base_models/Qwen-8B \
--hf-token <HF_TOKEN>
```

## The launcher

Everything is launched through `scripts/sbatch_launch.py`:

```shell
python scripts/sbatch_launch.py <mode> <model_name> <method>
```

- `<mode>` — one of `prepare`, `sweep`, `sweep_js`, `run`, `test`, `test_maj`.
- `<model_name>` — `Llama-1B`, `Llama-8B`, `Qwen-1B`, or `Qwen-8B`.
- `<method>` — one of the methods below, or `all` to launch every method (works for `prepare`, `run`, `test`, and `test_maj`).

The launcher wraps each command in an `sbatch` call: training/testing goes through `slurm/sbatch/train.slurm` (`build_sbatch`) and data preparation through `slurm/sbatch/preprocessdata.slurm` (`build_prepare_sbatch`). **To run on a different scheduler (or directly on the current node), edit `build_sbatch` and `build_prepare_sbatch` in `scripts/sbatch_launch.py`.** Per-model GPU counts and batch sizes live in `MODEL_ARGS`, tuned learning rates in the `LR` dict, and the sweep grids in `SWEEP_LR` / `SWEEP_JS`.

### Methods

| Method | Description | Thesis name | EMNLP name |
|---|---|---|---|
| `single_0`, `single_1`, `single_2` | Train on the 1st / 2nd / 3rd template of each dataset (single-template baselines). | Single first / second / third template | Single (baseline) = `single_0` |
| `single_random` | One template per dataset, chosen deterministically from the seed. | Single random template | – |
| `single_worst`, `single_best` | The worst / best template per dataset, read from `selected_templates/<model>_{worst,best}.json`. | Single worst / best template | – |
| `all_shuffled` | All majority templates per example, shuffled together (multi-template baseline). | All shuffled (majority templates) | All majority shuffled |
| `all_shuffled_2_templates`, `all_shuffled_3_templates` | Like `all_shuffled` but capped at 2 / 3 templates (template-count sweep). | Single first two / three templates | – |
| `all_shuffled_non_majority` | `all_shuffled` over all templates, not only the majority ones (`train_template_mode=all`). | All shuffled all templates | All shuffled |
| `all_in_one_batch` | All templates of an example mixed together within each batch. | All-in-One-Batch | All in one batch |
| `one_at_a_time` | Each template's batch processed one after another. | One-at-a-Time | One at a time |
| `coin` | CoIN contrastive loss, label-pooled (`pool_mode=lm`). | CoIN | CoIN |
| `coin_gen` | CoIN prompt-pooled variant (`pool_mode=gen`). | – | – |
| `ppcl` | PPCL: cross-entropy + JS-divergence consistency across templates. | PPCL | PPCL |
| `ties` | TIES gradient aggregation (`sign_agreement` + magnitude trim 0.2). | Prompt-TIES | – |
| `dare_ties` | DARE-TIES gradient aggregation (`sign_agreement` + Bernoulli trim 0.2). | Prompt-DARE | – |
| `all_in_one_batch_all`, `one_at_a_time_all` | `all_in_one_batch` / `one_at_a_time` on all templates instead of the majority templates. | – | All in one batch / One at a time |

`ties`/`dare_ties` use the gradient-aggregation recipe (`custom_full_finetune_distributed.py`); every other method uses `src/baselines/baseline_trainer.py`.

## Reproducing the papers

The commands below reproduce the **thesis**: every method trains on the majority templates (the default
`train_template_mode: majority`) and is tested on all templates. CoIN and PPCL need label-consistent templates, so they
always train on the majority templates.

The **EMNLP 2026** paper uses the same learning rates (its Table 4 = the `LR` dict in `scripts/sbatch_launch.py`) but
trains the data-construction methods on **all** templates. Its methods map to these launcher methods (`prepare`, `run`
and `test` them like any other):

| EMNLP name | Method |
|---|---|
| Single (baseline) | `single_0` |
| Single (5 ep.) | `single_0` with `epochs: 5` in `cfgs/base_config.yaml` |
| All shuffled / All majority shuffled | `all_shuffled_non_majority` / `all_shuffled` |
| All in one batch / One at a time | `all_in_one_batch_all` / `one_at_a_time_all` |
| PPCL / CoIN | `ppcl` / `coin` |
| Table 5 (PPCL weight sweep, Qwen3-0.6B) | `sweep_js Qwen-1B ppcl` |

The EMNLP numbers were computed with an earlier version of the evaluation (three more test templates), so rerunning
gives close but not identical numbers. The exact EMNLP results are in
[`pal-results-emnlp2026`](https://huggingface.co/datasets/prompt-agnostic-language-models/pal-results-emnlp2026).

## Experiments

### Data preparation

Prepare once per model. Several methods share the same prepared data, so `all` deduplicates down to the distinct datasets it needs (12 jobs per model):

```shell
python scripts/sbatch_launch.py prepare Llama-1B all
python scripts/sbatch_launch.py prepare Llama-8B all
python scripts/sbatch_launch.py prepare Qwen-1B all
python scripts/sbatch_launch.py prepare Qwen-8B all
```

You can also prepare the data for a single method, e.g. `python scripts/sbatch_launch.py prepare Llama-1B ppcl`.

Each `prepare` job runs `src/data/prepare_data.py` on a CPU node and does the whole pipeline (download → tokenize → batch → merge) sequentially. For a faster parallel run, set `launch_sbatch=True save_intermediate=True` in `cfgs/base_data_config.yaml` (fans out a Slurm array over the individual datasets), then run `prepare` again to merge them.

### Sweeps

```shell
# Learning-rate sweeps (grid = SWEEP_LR)
python scripts/sbatch_launch.py sweep Llama-1B single_0
python scripts/sbatch_launch.py sweep Llama-1B ppcl
python scripts/sbatch_launch.py sweep Llama-1B coin
# ... repeat for Llama-8B, Qwen-1B, Qwen-8B

# JS-loss-factor sweep for ppcl (grid = SWEEP_JS, at a fixed lr)
python scripts/sbatch_launch.py sweep_js Llama-1B ppcl
python scripts/sbatch_launch.py sweep_js Llama-8B ppcl
python scripts/sbatch_launch.py sweep_js Qwen-1B ppcl
python scripts/sbatch_launch.py sweep_js Qwen-8B ppcl
```

After the sweeps, put the best learning rates in the `LR` dict in `scripts/sbatch_launch.py` (our tuned values are already there) and the tuned `js_loss_factor` under `ppcl:` in `cfgs/base_config.yaml`.

### Run experiments

`run` trains a method and automatically tests it afterwards on the majority templates (`run_test_after_training=True`).

```shell
python scripts/sbatch_launch.py run Llama-1B all
python scripts/sbatch_launch.py run Llama-8B all
python scripts/sbatch_launch.py run Qwen-1B all
python scripts/sbatch_launch.py run Qwen-8B all
```

Replace `all` with a single method to launch just that run.

### Test

Training already tests on the majority templates. Run a **separate** test for the all-template evaluation (this is the main robustness metric, written to `test_prediction_data.json`):

```shell
python scripts/sbatch_launch.py test Llama-1B all   # eval_template_mode=all
```

For the CoIN / PPCL read-out figures, also run `test_maj`, which re-tests on the majority templates and additionally computes the (expensive) JS-divergence and hidden-state-similarity metrics:

```shell
python scripts/sbatch_launch.py test_maj Llama-1B all
```

### Evaluate

`compare_runs.py` reads the test artifacts under `<project_dir>/artifacts/<model>/<run>/`, (re)builds per-run results, and compares the methods listed in an experiment config:

```shell
python src/eval/compare_runs.py --config cfgs/main_experiments.yaml
python src/eval/compare_runs.py --config cfgs/template_num_experiments.yaml
python src/eval/compare_runs.py --config cfgs/coin_readout_experiments.yaml
```

Any setting is overridable on the CLI, e.g. `... --config cfgs/main_experiments.yaml metric=em`.

### Paper figures

The paper plots live in `scripts/plots/` and each reads an experiment config:

```shell
python scripts/plots/build_robustness_grid_plot.py --config cfgs/main_experiments.yaml
python scripts/plots/build_robustness_grid_plot.py --config cfgs/main_experiments.yaml metric=rank_acc
python scripts/plots/build_frontier_plot.py        --config cfgs/main_experiments.yaml
python scripts/plots/build_frontier_plot.py        --config cfgs/main_experiments.yaml split=val template_mode=majority
python scripts/plots/build_correlation_table.py    --config cfgs/main_experiments.yaml
python scripts/plots/build_gradient_depth_plot.py
python scripts/plots/build_template_count_plot.py  --config cfgs/template_num_experiments.yaml side_by_side=true
python scripts/plots/build_template_choice_plot.py --config cfgs/template_num_experiments.yaml
python scripts/plots/build_ppcl_coin_plots.py      --config cfgs/coin_readout_experiments.yaml
```

### Dataset statistics

```shell
python scripts/get_datasets_statistics.py --config cfgs/base_data_config.yaml
```

## Citation

If you use this work, please cite the EMNLP paper, and the thesis for Prompt-TIES / Prompt-DARE or the template ablations:

```bibtex
@inproceedings{sadrieh-stefanik-2026-prompt,
  title     = {Prompt-Robust Language Models: Which Training Strategies Work?},
  author    = {Sadrieh, Frederic and {\v{S}}tef{\'a}nik, Michal},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  pages     = {40490--40507},
  url       = {https://aclanthology.org/2026.findings-emnlp.1900/},
}

@misc{sadrieh2026promptagnosticlanguagemodels,
  title         = {Prompt-agnostic Language Models},
  author        = {Frederic Sadrieh},
  year          = {2026},
  eprint        = {2610.37683},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.37683},
}
```
