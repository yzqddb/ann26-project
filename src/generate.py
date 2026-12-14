#!/usr/bin/env python3
"""用 vLLM 批量生成中文回答。

输入 JSONL 每行至少含 id / prompt；输出在原有字段上追加 response。
用法（服务器上）：
  python -m src.generate --input data/zh_test/zh_test.jsonl \
      --output /data/outputs/zh_e0.jsonl --temperature 0 --max-tokens 512
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def main() -> int:
    ap = argparse.ArgumentParser(description="vLLM 批量生成")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="/data/models/Qwen2.5-7B-Instruct-ms")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--adapter", default=None, help="可选 LoRA adapter 目录")
    ap.add_argument("--lora-rank", type=int, default=16)
    args = ap.parse_args()

    rows = []
    with Path(args.input).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break
    print(f"loaded {len(rows)} prompts from {args.input}", flush=True)

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
        enable_lora=args.adapter is not None,
        max_lora_rank=args.lora_rank,
    )
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]
    params = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        stop=["<|im_end|>", "<|endoftext|>"],
    )

    t0 = time.time()
    lora_request = (
        LoRARequest("e2", 1, args.adapter) if args.adapter else None
    )
    outputs = llm.generate(prompts, params, lora_request=lora_request)
    print(f"generated in {time.time() - t0:.1f}s", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row, req in zip(rows, outputs):
            for k, sample in enumerate(req.outputs):
                rec = dict(row)
                rec["response"] = sample.text.strip()
                rec["sample_idx"] = k
                rec["model"] = args.model
                rec["adapter"] = args.adapter
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows) * args.n} rows to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
