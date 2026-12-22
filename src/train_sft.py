"""QLoRA SFT for the self-generated constraint-following data (L4-optimized + auto-resume).

Usage:
    python -m src.train_sft \
        --train /content/work/sft_v2_1600.jsonl \
        --output /content/drive/MyDrive/ann26_v2/e2_v2_s42 \
        --epochs 2 --lr 2e-4 --max-len 1024 --batch-size 4 --grad-accum 4 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    ap.add_argument("--train", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N rows")
    return ap.parse_args()


def build_rows(path: str, tokenizer, max_len: int, limit: int = 0) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            assert msgs[0]["role"] == "user" and msgs[-1]["role"] == "assistant"
            prompt_text = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError(f"prompt is not a prefix of the full conversation: {row['id']}")
            labels = list(full_ids)
            for i in range(len(prompt_ids)):
                labels[i] = -100
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
                labels = labels[:max_len]
            n_resp = sum(1 for x in labels if x != -100)
            if n_resp < 4:
                continue
            rows.append(
                {
                    "input_ids": full_ids,
                    "labels": labels,
                    "attention_mask": [1] * len(full_ids),
                    "length": len(full_ids),
                }
            )
    if limit:
        rows = rows[:limit]
    return rows


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, masks = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            masks.append(f["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def find_latest_checkpoint(output_dir: str) -> str | None:
    p = Path(output_dir)
    if not p.exists():
        return None
    ckpts = sorted(
        (d for d in p.glob("checkpoint-*") if d.is_dir()),
        key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    rows = build_rows(args.train, tokenizer, args.max_len, args.limit)
    lengths = sorted(r["length"] for r in rows)
    print(
        f"train rows={len(rows)} tokens p50={lengths[len(lengths)//2]} "
        f"p95={lengths[int(len(lengths)*0.95)]} max={lengths[-1]}",
        flush=True,
    )
    ds = Dataset.from_list(rows)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs_kwargs = dict(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=6,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        group_by_length=True,
        length_column_name="length",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    valid_fields = set(TrainingArguments.__dataclass_fields__.keys())
    targs = TrainingArguments(**{k: v for k, v in targs_kwargs.items() if k in valid_fields})

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    resume = find_latest_checkpoint(args.output)
    if resume:
        print(f"resuming SFT from {resume}", flush=True)
    start = time.time()
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"training done in {(time.time() - start)/60:.1f} min; adapter at {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
