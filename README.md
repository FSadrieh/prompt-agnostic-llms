Prompt agnostic LLMs: How can we increase model robustness for different prompt formulations?

Overleaf: https://www.overleaf.com/project/68a7d2094926d36cb3831587
Wandb: https://wandb.ai/transformersclub/prompt-agnostic-llms/workspace


## Set up:

```shell
git clone ...
cd ...
uv venv
source .venv/bin/activate
uv sync
```

## Variables to change
All config variables are in ```cfgs/base_config.yaml``` for training and ```cfgs/base_data_config.yaml``` for the data preparation

Especially if you want the data and artifacts to be in another folder change ```project_dir``` in both

The scripts in this repo use the short model names `Llama-1B`, `Llama-8B`, `Qwen-1B`, and `Qwen-8B`.
The code also accepts the upstream download IDs (`Llama-3.2-1B`, `Llama-3.1-8B`, `Qwen3-0.6B-Base`, `Qwen3-8B-Base`) as aliases.

## Download the models

```shell
tune download meta-llama/Llama-3.2-1B \
--output-dir <project_dir>/base_models/Llama-1B \
--ignore-patterns "original/consolidated.00.pth" \
--hf-token <HF_TOKEN> \
```

```shell
tune download meta-llama/Llama-3.1-8B \
--output-dir <project_dir>/base_models/Llama-8B \
--ignore-patterns "original/consolidated.00.pth" \
--hf-token <HF_TOKEN> \
```

```shell
tune download Qwen/Qwen3-0.6B-Base \
--output-dir <project_dir>/base_models/Qwen-1B \
--ignore-patterns "original/consolidated.00.pth" \
--hf-token <HF_TOKEN> \
```

```shell
tune download Qwen/Qwen3-8B-Base \
--output-dir <project_dir>/base_models/Qwen-8B \
--ignore-patterns "original/consolidated.00.pth" \
--hf-token <HF_TOKEN> \
```


## Data preparation:
python scripts/download_benchmark_from_hub.py 

## Sweeps
qsub -v BATCH_MODE=single_one sweep_qsub_array.sh
qsub -v BATCH_MODE=coin sweep_qsub_array.sh


## Run experiments
qsub scripts/benchmark/launch_runs_qsub_array.sh



## OLD
I have prepared the script:
```scripts/benchmark/prepare_data.sh```

Note: the `story_cloze` dataset is special-cased. For the benchmark's current `2016` split, the code will try to auto-download public CSV mirrors if the files are missing. If that fallback is unavailable or you use another split/config, download the CSVs via the official form linked by Hugging Face (`http://goo.gl/forms/aQz39sdDrO`) and place them in `data/` or point `STORY_CLOZE_DIR` to the folder containing the extracted CSV files.

It has two modes parallel which creates one python command per dataset, which is good for preparing the datasets in parallel. If you do not have the capability to launch so many runs you can use the batched version which is much slower but does everything in one python call.

To get the learning rates we would want to sweep some learning rates. I have created the script ```scripts/benchmark/launch_sweep.sh``` this launches for each model and lr one run. Again I would let it launch one slurm job per run.

Currently we have two modes so run:

```shell
    ./scripts/benchmark/launch_sweep.sh single_one

    ./scripts/benchmark/launch_sweep.sh coin
```


Based on the sweeps we need to fill in the LRs in ```scripts/benchmark/launch_runs.sh```

Same concept as for all scripts applies. By default it creates all runs back-to-back but if you change out the run with am sbatch or something similar you can paralleize it.

For PBS/qsub-based clusters, use ```scripts/benchmark/launch_runs_qsub_array.sh```. It defines a 20-task array job where each array index launches exactly one `(model, batch_mode)` combination.

```shell
qsub scripts/benchmark/launch_runs_qsub_array.sh
```

To inspect a single task locally without starting training, you can dry-run one array index:

```shell
DRY_RUN=1 TASK_INDEX=1 bash scripts/benchmark/launch_runs_qsub_array.sh
```

## Eval
TODO
