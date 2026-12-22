"""SFT / DPO 共用的 QLoRA 加载、checkpoint 续训与 dataclass 参数兼容工具。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """返回 output_dir 下步数最大的 checkpoint-* 目录路径，不存在时返回 None。"""
    p = Path(output_dir)
    if not p.exists():
        return None
    ckpts = sorted(
        (d for d in p.glob("checkpoint-*") if d.is_dir()),
        key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def filter_dataclass_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """仅保留目标 dataclass 在当前 transformers/trl 版本中支持的字段。"""
    valid = set(cls.__dataclass_fields__.keys())
    return {k: v for k, v in kwargs.items() if k in valid}


def load_tokenizer(model_name: str, padding_side: str = "right"):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_qlora_base_model(model_name: str):
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)


def default_lora_config():
    from peft import LoraConfig

    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(DEFAULT_LORA_TARGETS),
    )
