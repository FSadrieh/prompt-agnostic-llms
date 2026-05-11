"""File for defining the model arguments. Update if you want a new model."""

import os

from omegaconf import DictConfig, OmegaConf


# Model-specific configurations
def get_model_cfg(model_name: str, project_dir: str, lora: bool, instruct: bool) -> dict:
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
                "_component_": "torchtune.models.llama3_2.lora_llama3_2_1b",
                "lora_attn_modules": ["q_proj", "v_proj", "output_proj"],
                "apply_lora_to_mlp": True,
                "apply_lora_to_output": False,
                "lora_rank": 64,  # higher increases accuracy and memory
                "lora_alpha": 128,  # usually alpha=2*rank
                "lora_dropout": 0.0,
            }
            if lora
            else {
                "_component_": "torchtune.models.llama3_2.llama3_2_1b",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Llama-3.2-1B-Instruct" if instruct else f"{model_dir}/Llama-3.2-1B",
                "checkpoint_files": ["model.safetensors"],
                "model_type": "LLAMA3_2",
            },
        },
        "Llama-8B": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": f"{model_dir}/Llama-3_1-8B/original/tokenizer.model",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.llama3_1.lora_llama3_1_8b",
                "lora_attn_modules": ["q_proj", "v_proj", "output_proj"],
                "apply_lora_to_mlp": True,
                "apply_lora_to_output": False,
                "lora_rank": 64,  # higher increases accuracy and memory
                "lora_alpha": 128,  # usually alpha=2*rank
                "lora_dropout": 0.0,
            }
            if lora
            else {
                "_component_": "torchtune.models.llama3_1.llama3_1_8b",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Llama-3_1-8B-Instruct" if instruct else f"{model_dir}/Llama-3_1-8B",
                "checkpoint_files": [
                    "model-00001-of-00004.safetensors",
                    "model-00002-of-00004.safetensors",
                    "model-00003-of-00004.safetensors",
                    "model-00004-of-00004.safetensors",
                ],
                "model_type": "LLAMA3",
            },
        },
        "Qwen-1B": {
            "tokenizer": {
                "_component_": "torchtune.models.qwen3.qwen3_tokenizer",
                "path": f"{model_dir}/Qwen3-0.6B-Base/vocab.json",
                "merges_file": f"{model_dir}/Qwen3-0.6B-Base/merges.txt",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.qwen3.lora_qwen3_0_6b_instruct",
                "lora_attn_modules": ["q_proj", "v_proj", "output_proj"],
                "apply_lora_to_mlp": True,
                "apply_lora_to_output": False,
                "lora_rank": 16,  # higher increases accuracy and memory
                "lora_alpha": 32,  # usually alpha=2*rank
                "lora_dropout": 0.0,
            }
            if lora
            else {
                "_component_": "torchtune.models.qwen3.qwen3_0_6b_instruct",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Qwen3-0.6B-Instruct" if instruct else f"{model_dir}/Qwen3-0.6B-Base",
                "checkpoint_files": [
                    "model.safetensors",
                ],
                "model_type": "QWEN3",
            },
        },
        "Qwen-8B": {
            "tokenizer": {
                "_component_": "torchtune.models.qwen3.qwen3_tokenizer",
                "path": f"{model_dir}/Qwen3-8B-Base/vocab.json",
                "merges_file": f"{model_dir}/Qwen3-8B-Base/merges.txt",
                "max_seq_len": None,
            },
            "model": {
                "_component_": "torchtune.models.qwen3.lora_qwen3_8b_instruct",
                "lora_attn_modules": ["q_proj", "v_proj", "output_proj"],
                "apply_lora_to_mlp": True,
                "apply_lora_to_output": False,
                "lora_rank": 16,  # higher increases accuracy and memory
                "lora_alpha": 32,  # usually alpha=2*rank
                "lora_dropout": 0.0,
            }
            if lora
            else {
                "_component_": "torchtune.models.qwen3.qwen3_8b_instruct",
            },
            "checkpointer": {
                "checkpoint_dir": f"{model_dir}/Qwen3-8B-Instruct" if instruct else f"{model_dir}/Qwen3-8B-Base",
                "checkpoint_files": [
                    "model-00001-of-00005.safetensors",
                    "model-00002-of-00005.safetensors",
                    "model-00003-of-00005.safetensors",
                    "model-00004-of-00005.safetensors",
                    "model-00005-of-00005.safetensors",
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
    model_cfg = get_model_cfg(
        base_cfg.get("model_name"), base_cfg.get("project_dir"), base_cfg.get("lora", False), base_cfg.get("instruct", False)
    )
    model_cfg = OmegaConf.create(model_cfg)
    return OmegaConf.merge(base_cfg, model_cfg)
