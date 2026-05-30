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

