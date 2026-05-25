Prompt agnostic LLMs: How can we increase model robustness for different prompt formulations?

Anonymized GitHub repository for our paper Prompt Agnostic LLMs

## Set up:

```shell
git clone ...
cd prompt-agnostic-llms
uv venv
source .venv/bin/activate
uv sync
```

## Variables to change
All config variables are in ```cfgs/base_config.yaml``` for training and ```cfgs/base_data_config.yaml``` for the data preparation

Especially if you want the data and artifacts to be in another folder change ```data_dir``` or ```project_dir``` in both

The scripts in this repo use the short model names `Llama-1B`, `Llama-8B`, `Qwen-1B`, and `Qwen-8B`.

## Download the models

```shell
tune download meta-llama/Llama-3.2-1B \
--output-dir <project_dir>/base_models/Llama-1B \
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
--hf-token <HF_TOKEN> \
```

```shell
tune download Qwen/Qwen3-8B-Base \
--output-dir <project_dir>/base_models/Qwen-8B \
--hf-token <HF_TOKEN> \
```

## Experiments
Below are all commands to reproduce our experiments. Before launching, have a look at ```cfgs/base_config.yaml``` for training, ```cfgs/base_data_config.yaml``` for data preparation, and ```scripts/launch.py``` for launch-specific arguments such as the number of GPUs.

By default ```launch.py``` runs commands directly on the current node. To launch on a Slurm cluster or any other job scheduler, edit the ```build_prepare_launch_script``` and ```build_launch_script``` functions in ```scripts/launch.py``` to wrap the command in your scheduler script (e.g. pipe it into an sbatch file).

After the sweeps, put the best learning rates in the ```LR``` dictionary in ```launch.py``` (our tuned values are already there). Put the tuned ```js_loss_factor``` under the ```ppcl:``` section in ```cfgs/base_config.yaml```.

### Data preparation:
We only need to prepare once for Llama and Qwen
```shell
# Llama
python scripts/launch.py prepare Llama-1B coin
python scripts/launch.py prepare Llama-1B ppcl
python scripts/launch.py prepare Llama-1B single_all_random
python scripts/launch.py prepare Llama-1B single_all_random_majority
python scripts/launch.py prepare Llama-1B single_all_templates_per_batch
python scripts/launch.py prepare Llama-1B single_one
python scripts/launch.py prepare Llama-1B single_one_template_per_batch

# Qwen
python scripts/launch.py prepare Qwen-1B coin
python scripts/launch.py prepare Qwen-1B ppcl
python scripts/launch.py prepare Qwen-1B single_all_random
python scripts/launch.py prepare Qwen-1B single_all_random_majority
python scripts/launch.py prepare Qwen-1B single_all_templates_per_batch
python scripts/launch.py prepare Qwen-1B single_one
python scripts/launch.py prepare Qwen-1B single_one_template_per_batch
```

### Sweeps
```shell
# JS loss factor sweeps
python scripts/launch.py sweep_js Llama-1B ppcl
python scripts/launch.py sweep_js Llama-8B ppcl
python scripts/launch.py sweep_js Qwen-1B ppcl
python scripts/launch.py sweep_js Qwen-8B ppcl

# LR sweeps
python scripts/launch.py sweep Llama-1B single_one
python scripts/launch.py sweep Llama-1B ppcl
python scripts/launch.py sweep Llama-1B coin

python scripts/launch.py sweep Llama-8B single_one
python scripts/launch.py sweep Llama-8B ppcl
python scripts/launch.py sweep Llama-8B coin

python scripts/launch.py sweep Qwen-1B single_one
python scripts/launch.py sweep Qwen-1B ppcl
python scripts/launch.py sweep Qwen-1B coin

python scripts/launch.py sweep Qwen-8B single_one
python scripts/launch.py sweep Qwen-8B ppcl
python scripts/launch.py sweep Qwen-8B coin
```

### Run experiments
```shell
# Llama-1B
python scripts/launch.py run Llama-1B coin
python scripts/launch.py run Llama-1B ppcl
python scripts/launch.py run Llama-1B single_all_random
python scripts/launch.py run Llama-1B single_all_random_majority
python scripts/launch.py run Llama-1B single_all_templates_per_batch
python scripts/launch.py run Llama-1B single_one
python scripts/launch.py run Llama-1B single_one_template_per_batch

# Llama-8B
python scripts/launch.py run Llama-8B coin
python scripts/launch.py run Llama-8B ppcl
python scripts/launch.py run Llama-8B single_all_random
python scripts/launch.py run Llama-8B single_all_random_majority
python scripts/launch.py run Llama-8B single_all_templates_per_batch
python scripts/launch.py run Llama-8B single_one
python scripts/launch.py run Llama-8B single_one_template_per_batch

# Qwen-1B
python scripts/launch.py run Qwen-1B coin
python scripts/launch.py run Qwen-1B ppcl
python scripts/launch.py run Qwen-1B single_all_random
python scripts/launch.py run Qwen-1B single_all_random_majority
python scripts/launch.py run Qwen-1B single_all_templates_per_batch
python scripts/launch.py run Qwen-1B single_one
python scripts/launch.py run Qwen-1B single_one_template_per_batch

# Qwen-8B
python scripts/launch.py run Qwen-8B coin
python scripts/launch.py run Qwen-8B ppcl
python scripts/launch.py run Qwen-8B single_all_random
python scripts/launch.py run Qwen-8B single_all_random_majority
python scripts/launch.py run Qwen-8B single_all_templates_per_batch
python scripts/launch.py run Qwen-8B single_one
python scripts/launch.py run Qwen-8B single_one_template_per_batch
```

### Evaluate
```shell
python src/eval/compare_runs.py Llama-1B_single_one Llama-1B_single_all_random Llama-1B_single_one_template_per_batch Llama-1B_single_all_templates_per_batch Llama-1B_coin Llama-1B_ppcl Llama-1B_single_all_random_majority --model Llama-1B
python src/eval/compare_runs.py Qwen-1B_single_one Qwen-1B_single_all_random Qwen-1B_single_one_template_per_batch Qwen-1B_single_all_templates_per_batch Qwen-1B_coin Qwen-1B_ppcl Qwen-1B_single_all_random_majority --model Qwen-1B
python src/eval/compare_runs.py Qwen-8B_single_one Qwen-8B_single_all_random Qwen-8B_single_one_template_per_batch Qwen-8B_single_all_templates_per_batch Qwen-8B_coin Qwen-8B_ppcl Qwen-8B_single_all_random_majority --model Qwen-8B
python src/eval/compare_runs.py Llama-8B_single_one Llama-8B_single_all_random Llama-8B_single_one_template_per_batch Llama-8B_single_all_templates_per_batch Llama-8B_coin Llama-8B_ppcl Llama-8B_single_all_random_majority --model Llama-8B
```

If you want to reproduce the dataset statistics use ```scripts/get_datasets_statistics.py --config cfgs/base_data_config.yaml```

To reproduce the paper script use ```src/eval/build_paper_plot.py``` and see the file for more instructions.