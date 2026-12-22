"""On-policy QLoRA-DPO (E0 -> DPO) on same-prompt (strict_pass, strict_fail) pairs.

Designed for 24GB L4 / 4090:
- ref_model=None + peft_config so TRL toggles adapters instead of loading a 2nd 7B model;
- precompute_ref_log_probs=True to cut training wall-clock;
- save_steps=50 + auto-resume from latest checkpoint;
- step-0 decoded chosen/rejected sanity check to catch double chat-template bugs.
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
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    ap.add_argument("--train", required=True, help="dpo_v2.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-prompt-len", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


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

    rows = []
    with Path(args.train).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append({"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]})
    if args.limit:
        rows = rows[: args.limit]
    print(f"loaded {len(rows)} DPO pairs from {args.train}", flush=True)
    ds = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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

    dpo_kwargs = dict(
        output_dir=args.output,
        beta=args.beta,
        loss_type="sigmoid",
        max_length=args.max_len,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    if "max_prompt_length" in DPOConfig.__dataclass_fields__:
        dpo_kwargs["max_prompt_length"] = args.max_prompt_len
    if "precompute_ref_log_probs" in DPOConfig.__dataclass_fields__:
        dpo_kwargs["precompute_ref_log_probs"] = True
    dpo_cfg = DPOConfig(**dpo_kwargs)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora,
    )

    # Step-0 chat-template 完整性检查（防止双重 <|im_start|>）
    sample_row = trainer.train_dataset[0]
    if "prompt_input_ids" in sample_row and "chosen_input_ids" in sample_row:
        p_dec = tokenizer.decode(sample_row["prompt_input_ids"], skip_special_tokens=False)
        c_dec = tokenizer.decode(sample_row["chosen_input_ids"], skip_special_tokens=False)
        print(f"[DPO step-0 check] prompt_head={p_dec[:140]!r}", flush=True)
        print(f"[DPO step-0 check] chosen_head={c_dec[:140]!r}", flush=True)
        if p_dec.count("<|im_start|>user") != 1:
            raise RuntimeError(f"unexpected chat template count in prompt: {p_dec[:200]!r}")

    resume = find_latest_checkpoint(args.output)
    if resume:
        print(f"resuming DPO from {resume}", flush=True)
    start = time.time()
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"DPO done in {(time.time() - start)/60:.1f} min; adapter at {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
