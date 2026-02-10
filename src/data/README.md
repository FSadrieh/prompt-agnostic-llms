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
- Saves tokenized data to `data/tokenized/<tokenizer_name>/<data_mode>/<hf_dataset_id>/<subset>/<hf_split>/`

### Stage 3: Batching (`batch_data.py`)
- Groups tokenized samples into batches
- Supports multiple data modes:
  - `single_sample_batch`: One sample per batch
  - `single_template_batches`: Samples from same template grouped together
- Looking at our merged dataset level
- Saves final processed datasets to `data/<dataset_name>/<tokenizer_name>/<data_mode>/<split>_<batch_size>_<firstn_datasets>`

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
