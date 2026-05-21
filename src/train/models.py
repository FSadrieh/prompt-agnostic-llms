"""File for defining the model arguments. Update if you want a new model."""

import os

from omegaconf import DictConfig, OmegaConf


MODEL_NAME_ALIASES = {
    "Llama-1B": "Llama-1B",
    "Llama-3.2-1B": "Llama-1B",
    "meta-llama/Llama-3.2-1B": "Llama-1B",
    "Llama-8B": "Llama-8B",
    "Llama-3.1-8B": "Llama-8B",
    "meta-llama/Llama-3.1-8B": "Llama-8B",
    "Qwen-1B": "Qwen-1B",
    "Qwen3-0.6B-Base": "Qwen-1B",
    "Qwen/Qwen3-0.6B-Base": "Qwen-1B",
    "Qwen-8B": "Qwen-8B",
    "Qwen3-8B-Base": "Qwen-8B",
    "Qwen/Qwen3-8B-Base": "Qwen-8B",
}


def normalize_model_name(model_name: str) -> str:
    """Map upstream download IDs to the canonical names used by scripts in this repo."""
    canonical_name = MODEL_NAME_ALIASES.get(model_name)
    if canonical_name is None:
        supported_models = ", ".join(sorted(MODEL_NAME_ALIASES))
        raise ValueError(f"Model '{model_name}' not found in registry. Supported names: {supported_models}.")
    return canonical_name


def _resolve_model_dir(model_root: str, *candidate_names: str) -> str:
    """Return the first existing model directory, falling back to the preferred name."""
    for candidate_name in candidate_names:
        candidate_path = os.path.join(model_root, candidate_name)
        if os.path.isdir(candidate_path):
            return candidate_path
    return os.path.join(model_root, candidate_names[0])


def _resolve_model_root(project_dir: str) -> str:
    """Find the base_models directory across common workspace layouts."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    abs_project_dir = os.path.abspath(project_dir)
    candidate_roots = [
        os.path.join(abs_project_dir, "base_models"),
        os.path.join(os.getcwd(), "base_models"),
        os.path.join(repo_root, "base_models"),
    ]
    if os.path.basename(abs_project_dir) == "data":
        candidate_roots.append(os.path.join(os.path.dirname(abs_project_dir), "base_models"))

    seen = set()
    for candidate_root in candidate_roots:
        candidate_root = os.path.abspath(candidate_root)
        if candidate_root in seen:
            continue
        seen.add(candidate_root)
        if os.path.isdir(candidate_root):
            return candidate_root

    return os.path.abspath(candidate_roots[0])


# Model-specific configurations
def get_model_cfg(model_name: str, project_dir: str, lora: bool, instruct: bool) -> dict:
    """Retrieve model-specific configuration."""
    model_dir = _resolve_model_root(project_dir)
    model_name = normalize_model_name(model_name)

    llama_1b_base_dir = _resolve_model_dir(model_dir, "Llama-1B", "Llama-3.2-1B")
    llama_1b_instruct_dir = _resolve_model_dir(model_dir, "Llama-1B-Instruct", "Llama-3.2-1B-Instruct")
    llama_8b_base_dir = _resolve_model_dir(model_dir, "Llama-8B", "Llama-3.1-8B", "Llama-3_1-8B")
    llama_8b_instruct_dir = _resolve_model_dir(model_dir, "Llama-8B-Instruct", "Llama-3.1-8B-Instruct", "Llama-3_1-8B-Instruct")
    qwen_1b_base_dir = _resolve_model_dir(model_dir, "Qwen-1B", "Qwen3-0.6B-Base")
    qwen_1b_instruct_dir = _resolve_model_dir(model_dir, "Qwen-1B-Instruct", "Qwen3-0.6B-Instruct")
    qwen_8b_base_dir = _resolve_model_dir(model_dir, "Qwen-8B", "Qwen3-8B-Base")
    qwen_8b_instruct_dir = _resolve_model_dir(model_dir, "Qwen-8B-Instruct", "Qwen3-8B-Instruct")

    models = {
        "Llama-1B": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": os.path.join(llama_1b_base_dir, "original", "tokenizer.model"),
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
                "checkpoint_dir": llama_1b_instruct_dir if instruct else llama_1b_base_dir,
                "checkpoint_files": ["model.safetensors"],
                "model_type": "LLAMA3_2",
            },
        },
        "Llama-8B": {
            "tokenizer": {
                "_component_": "torchtune.models.llama3.llama3_tokenizer",
                "path": os.path.join(llama_8b_base_dir, "original", "tokenizer.model"),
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
                "checkpoint_dir": llama_8b_instruct_dir if instruct else llama_8b_base_dir,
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
                "path": os.path.join(qwen_1b_base_dir, "vocab.json"),
                "merges_file": os.path.join(qwen_1b_base_dir, "merges.txt"),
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
                "checkpoint_dir": qwen_1b_instruct_dir if instruct else qwen_1b_base_dir,
                "checkpoint_files": [
                    "model.safetensors",
                ],
                "model_type": "QWEN3",
            },
        },
        "Qwen-8B": {
            "tokenizer": {
                "_component_": "torchtune.models.qwen3.qwen3_tokenizer",
                "path": os.path.join(qwen_8b_base_dir, "vocab.json"),
                "merges_file": os.path.join(qwen_8b_base_dir, "merges.txt"),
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
                "checkpoint_dir": qwen_8b_instruct_dir if instruct else qwen_8b_base_dir,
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
    return models[model_name]


def merge_model_config(base_cfg: DictConfig) -> DictConfig:
    """Merge base configuration with model-specific overrides."""
    model_name = normalize_model_name(base_cfg.get("model_name"))
    base_cfg = OmegaConf.merge(base_cfg, OmegaConf.create({"model_name": model_name}))
    model_cfg = get_model_cfg(
        model_name, base_cfg.get("project_dir"), base_cfg.get("lora", False), base_cfg.get("instruct", False)
    )
    model_cfg = OmegaConf.create(model_cfg)
    return OmegaConf.merge(base_cfg, model_cfg)
