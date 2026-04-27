"""File for defining the model arguments. Update if you want a new model."""

import os

from omegaconf import DictConfig, OmegaConf


# Model-specific configurations
def get_model_cfg(model_name: str, project_dir: str) -> dict:
    """Retrieve model-specific configuration."""
    model_dir = os.path.join(project_dir, "base_models")
    models = {
        "Llama-1B": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": f"{model_dir}/Llama-3.2-1B/original/tokenizer.model",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.llama3_2.llama3_2_1b",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Llama-3.2-1B",
                "checkpoint_files": ["model.safetensors"],
                "model_type": "LLAMA3_2",
            },
        },
        "Llama-1B-Instruct": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": f"{model_dir}/Llama-3.2-1B/original/tokenizer.model",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.llama3_2.llama3_2_1b",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Llama-3.2-1B-Instruct",
                "checkpoint_files": ["model.safetensors"],
                "model_type": "LLAMA3_2",
            },
        },
        "Llama-3B": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": f"{model_dir}/Llama-3.2-3B-Instruct/original/tokenizer.model",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.llama3_2.llama3_2_3b",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Llama-3.2-3B-Instruct",
                "checkpoint_files": [
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ],
                "model_type": "LLAMA3_2",
            },
        },
        "Qwen-1B": {
            "tokenizer": {
                "_component_": "torchtune.models.qwen3.qwen3_tokenizer",
                "path": f"{model_dir}/Qwen3-1.7B-Base/vocab.json",
                "merges_file": f"{model_dir}/Qwen3-1.7B-Base/merges.txt",
                "max_seq_len": None,
            },
            "model": {  # Tune only knows the instruct model for Qwen
                "_component_": "torchtune.models.qwen3.qwen3_1_7b_instruct",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Qwen3-1.7B-Base",
                "checkpoint_files": [
                    "model.safetensors",
                ],
                "model_type": "QWEN3",
            },
        },
        "Qwen-1B-Instruct": {
            "tokenizer": {
                "_component_": "torchtune.models.qwen3.qwen3_tokenizer",
                "path": f"{model_dir}/Qwen3-1.7B-Instruct/vocab.json",
                "merges_file": f"{model_dir}/Qwen3-1.7B-Instruct/merges.txt",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.qwen3.qwen3_1_7b_instruct",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Qwen3-1.7B-Instruct",
                "checkpoint_files": [
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ],
                "model_type": "QWEN3",
            },
        },
    }
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not found in registry.")
    return models[model_name]


def merge_model_config(base_cfg: DictConfig) -> DictConfig:
    """Merge base configuration with model-specific overrides."""
    model_cfg = get_model_cfg(base_cfg.get("model_name"), base_cfg.get("project_dir"))
    model_cfg = OmegaConf.create(model_cfg)
    return OmegaConf.merge(base_cfg, model_cfg)
