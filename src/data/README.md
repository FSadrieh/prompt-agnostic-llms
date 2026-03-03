# Data Preparation

This directory contains modules for preparing datasets for training, validation, and testing.

## Overview

Data preparation follows a three-stage pipeline:

1. **Download/Load** → Raw datasets from HuggingFace Hub
2. **Tokenize** → Apply templates and tokenize text
3. **Batch** → Group samples into batches based on data mode

## Directory Structure

```
data/
├── raw/              # Cached raw datasets from HuggingFace
├── tokenized/        # Tokenized datasets (intermediate)
└── <dataset_name>/   # Final processed datasets ready for training
```

## Data Flow

### Stage 1: Download (`download_data.py`)
- Loads datasets from HuggingFace Hub to local cache
- Retrieves the majority prompt templates for each dataset
- Looking at individual HF datasets
- Saves raw datasets to `data/raw/<hf_dataset_id>/<subset>/<hf_split>`

### Stage 2: Tokenization (`tokenize_data.py`)
- Applies prompt templates to create input-output pairs
- Tokenizes text using the specified tokenizer
- Looking at individual HF datasets
- Saves tokenized data to `data/<tokenizer_name>/<hf_dataset_id>/<subset>/<hf_split>/`

### Stage 3: Batching (`batch_data.py`)
- Groups tokenized samples into batches
- Supports multiple data modes:
  - `single_sample_batch`: One sample per batch
  - `single_template_batches`: Samples from same template grouped together
- Looking at our merged dataset level
- Saves final processed datasets to `data/<dataset_name>/<tokenizer_name>/<data_mode>/<split>_<batch_size>_<firstn_datasets>`
- For Slurm-array batching, each shard is saved independently as `data/<dataset_name>/<tokenizer_name>/<data_mode>/<split>_<batch_size>_<firstn_datasets>_<shard_id>`

## Modules

- **`dataset_definition.py`**: Defines which datasets to use for each split
- **`download_data.py`**: Handles dataset downloading and caching
- **`tokenize_data.py`**: Tokenizes datasets with prompt templates
- **`batch_data.py`**: Creates batches from tokenized data
- **`utils.py`**: Helper functions for paths, loading, and logging
- **`load_data.py`**: Runtime data loading for training

## Usage

Run `prepare_data.py` from the project root to prepare datasets for all splits (train/validation/test).

The preparation process automatically:
- Checks for existing processed data
- Reuses cached tokenized data when available
- Handles multiple datasets and combines them into unified splits

For array-based batching:
- Run `scripts/check_dataset_status.py` to generate `unprepared_datasets/<dataset_name>_<model_name>_<split>_<batch_size>_shards.txt`
- Submit `slurm/sbatch/submit_batching.sh <split> <dataset_name> <model_name> <batch_size>`
- Training can load either a merged processed dataset or all available processed shards

# Tokenization
We document in detail how we prepare the data for the model.
Lets assume we have the prompt: "This is a example prompt:"
With the expected label being: "Expected answer"

In Llama-3.2 instruction format it will look like this:
| Message          | <\|begin_of_text\|> | <\|start_header_id\|> | user  | <\|end_header_id\|> | \\n\\n | This  |  is   |  a    |  example |  prompt | :     | <\|eot_id\|> | <\|start_header_id\|> | assistant | <\|end_header_id\|> | \\n\\n | Expected |  answer | <\|eot_id\|> | <\|end_of_text\|> | <\|finetune_right_pad_id\|> | … |
| ---------------- | ------------------- | --------------------- | ----- | ------------------- | ------ | ----- | ----- | ----- | -------- | ------- | ----- | ------------ | --------------------- | --------- | ------------------- | ------ | -------- | ------- | ------------ | ----------------- | --------------------------- | - |
| Tokens           | 128000              | 128006                | 882   | 128007              | 271    | 2028  | 374   | 264   | 3187     | 10137   | 25    | 128009       | 128006                | 78191     | 128007              | 271    | 19430    | 4320    | 128009       | 128001            | 128004                      | … |
| Label            | \-100               | \-100                 | \-100 | \-100               | \-100  | \-100 | \-100 | \-100 | \-100    | \-100   | \-100 | \-100        | \-100                 | \-100     | \-100               | 19430  | 4320     | 128009  | \-100        | \-100             | \-100                       | … |
| Attention_mask   | 1                   | 1                     | 1     | 1                   | 1      | 1     | 1     | 1     | 1        | 1       | 1     | 1            | 1                     | 1         | 1                   | 1      | 1        | 1       | 1            | 1                 | 0                           | … |
|                  |                     |                       |       |                     |        |       |       |       |          |         |       |              |                       |           |                     |        |          |         |              |                   |                             |   |
| Left padded      |                     |                       |       |                     |        |       |       |       |          |         |       |              |                       |           |                     |        |          |         |              |                   |                             |   |
| Prompt           | 128000              | 128006                | 882   | 128007              | 271    | 2028  | 374   | 264   | 3187     | 10137   | 25    | 128009       | 128006                | 78191     | 128007              | 271    |          |         |              |                   |                             |   |
| Generation label |                     |                       |       |                     |        |       |       |       |          |         |       |              |                       |           |                     |        | 19430    | 4320    | 128009       |                   |                             |   |
