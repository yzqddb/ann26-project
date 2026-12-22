#!/usr/bin/env python3
"""用 vLLM 批量生成中文回答（修复 n>1 重复采样 + 分块落盘断点续跑 + 多样性熔断）。

输入 JSONL 每行至少含 id / prompt；输出在原有字段上追加 response / sample_idx。
用法：
  python -m src.generate --input data/generated/prompts_v2_2400.jsonl \
      --output /content/work/gen_v2_n4.jsonl --temperature 0.8 --n 4 --max-tokens 512
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def main() -> int:
    ap = argparse.ArgumentParser(description="vLLM 批量生成（v2 防重复 + 断点续跑）")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--chunk-size", type=int, default=250, help="每块 prompt 数，写完即 flush")
    ap.add_argument("--max-identical-rate", type=float, default=0.25, help="n>1 时的全同率熔断阈值")
    ap.add_argument("--adapter", default=None, help="可选 LoRA adapter 目录")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true", help="忽略已有输出从头生成")
    args = ap.parse_args()

    rows: list[dict] = []
    with Path(args.input).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break
    print(f"loaded {len(rows)} prompts from {args.input}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and out.exists():
        out.unlink()

    done_keys: set[tuple[str, int]] = set()
    existing_by_id: dict[str, set[str]] = defaultdict(set)
    if out.exists():
        with out.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done_keys.add((str(rec["id"]), int(rec.get("sample_idx", 0))))
                existing_by_id[str(rec["id"])].add(rec.get("response", ""))
        print(f"resuming: found {len(done_keys)} already-generated samples in {out}", flush=True)

    # 展开所有待生成 (prompt_idx, row, k)，始终用 n=1 + 独立 seed 避免 vLLM n>1 复用 RNG bug
    tasks: list[tuple[int, dict, int]] = []
    for idx, row in enumerate(rows):
        rid = str(row["id"])
        for k in range(args.n):
            if (rid, k) not in done_keys:
                tasks.append((idx, row, k))

    if not tasks:
        print("all requested samples already exist; skipping generation.", flush=True)
    else:
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            enable_prefix_caching=True,
            enable_lora=args.adapter is not None,
            max_lora_rank=args.lora_rank,
        )
        tok = llm.get_tokenizer()
        lora_request = LoRARequest("adapter", 1, args.adapter) if args.adapter else None
        eff_top_p = 1.0 if args.temperature == 0 else args.top_p

        t0 = time.time()
        chunk_tasks = max(1, args.chunk_size * args.n)
        written = 0
        with out.open("a", encoding="utf-8") as f:
            for start in range(0, len(tasks), chunk_tasks):
                batch = tasks[start : start + chunk_tasks]
                prompts = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for _, row, _ in batch
                ]
                params_list = [
                    SamplingParams(
                        n=1,
                        temperature=args.temperature,
                        top_p=eff_top_p,
                        max_tokens=args.max_tokens,
                        seed=args.seed + k * 100003 + idx,
                        stop=["<|im_end|>", "<|endoftext|>"],
                    )
                    for idx, _, k in batch
                ]
                outputs = llm.generate(prompts, params_list, lora_request=lora_request)
                for (_, row, k), req in zip(batch, outputs):
                    text = req.outputs[0].text.strip()
                    rec = dict(row)
                    rec["response"] = text
                    rec["sample_idx"] = k
                    rec["model"] = args.model
                    rec["adapter"] = args.adapter
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    existing_by_id[str(row["id"])].add(text)
                    written += 1
                f.flush()
                elapsed = time.time() - t0
                print(
                    f"chunk done: {written}/{len(tasks)} new samples ({elapsed:.1f}s)",
                    flush=True,
                )

    # 程序化多样性门控：n>1 且 temperature>0 时验证不存在采样退化
    if args.n > 1 and args.temperature > 0:
        target_ids = [str(r["id"]) for r in rows]
        identical = sum(1 for rid in target_ids if len(existing_by_id.get(rid, set())) <= 1)
        mean_unique = sum(len(existing_by_id.get(rid, set())) for rid in target_ids) / max(1, len(target_ids))
        ident_rate = identical / max(1, len(target_ids))
        print(
            f"diversity check: prompts={len(target_ids)} all_identical={identical} "
            f"({ident_rate:.3f}) mean_unique={mean_unique:.2f}/{args.n}",
            flush=True,
        )
        if ident_rate > args.max_identical_rate:
            raise RuntimeError(
                f"diversity gate failed: all_identical_rate={ident_rate:.3f} > {args.max_identical_rate}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
