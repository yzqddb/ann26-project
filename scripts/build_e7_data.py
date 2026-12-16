#!/usr/bin/env python3
"""构造 E7：count 类型过采样的 SFT 数据。

两步：
  # 1) 选出含 count 约束的训练 prompt
  python scripts/build_e7_data.py select \
      --prompts data/generated/prompts_3k.jsonl --prompts-out /data/outputs/e7_prompts.jsonl
  # 2) 用 n=6 的生成结果构造 2K 数据（count 约 500 条，其余从 E2 非 count 样本补齐）
  python scripts/build_e7_data.py build \
      --candidates /data/outputs/e7_candidates.jsonl \
      --base /data/outputs/sft_2k.jsonl \
      --out /data/outputs/sft_e7_2k.jsonl \
      --per-prompt 3 --count-budget 500 --total 2000
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.checker import check_item


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def has_count(row: dict) -> bool:
    return any(c.get("type") == "count" for c in row.get("constraints", []))


def cmd_select(args: argparse.Namespace) -> int:
    rows = [r for r in load_jsonl(args.prompts) if has_count(r)]
    write_jsonl(args.prompts_out, rows)
    print(f"selected {len(rows)} count prompts -> {args.prompts_out}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in load_jsonl(args.candidates):
        groups[row["id"]].append(row)

    sft: list[dict] = []
    stats = Counter()
    per_type = Counter()
    for rid in sorted(groups):
        rows = sorted(groups[rid], key=lambda r: r.get("sample_idx", 0))
        kept = 0
        for row in rows:
            stats["candidates"] += 1
            checked = check_item(row)
            if not checked["strict"]:
                continue
            stats["strict_pass"] += 1
            if kept >= args.per_prompt:
                continue
            sft.append(
                {
                    "id": rid,
                    "prompt": row["prompt"],
                    "constraints": row["constraints"],
                    "messages": [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row["response"]},
                    ],
                    "source": "e7_count",
                }
            )
            per_type[row["constraints"][0]["type"]] += 1
            kept += 1

    if len(sft) > args.count_budget:
        random.Random(args.seed).shuffle(sft)
        sft = sft[: args.count_budget]

    base = [r for r in load_jsonl(args.base) if not has_count(r)]
    random.Random(args.seed).shuffle(base)
    need = max(0, args.total - len(sft))
    base = base[:need]

    rows = sft + base
    random.Random(args.seed).shuffle(rows)
    write_jsonl(args.out, rows)
    print(
        json.dumps(
            {
                "candidates": stats["candidates"],
                "strict_pass": stats["strict_pass"],
                "count_samples": len(sft),
                "base_samples": len(base),
                "total": len(rows),
                "count_primary_types": dict(per_type),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"wrote {len(rows)} rows -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("select")
    p1.add_argument("--prompts", default="data/generated/prompts_3k.jsonl")
    p1.add_argument("--prompts-out", default="/data/outputs/e7_prompts.jsonl")
    p1.set_defaults(func=cmd_select)

    p2 = sub.add_parser("build")
    p2.add_argument("--candidates", default="/data/outputs/e7_candidates.jsonl")
    p2.add_argument("--base", default="/data/outputs/sft_2k.jsonl")
    p2.add_argument("--out", default="/data/outputs/sft_e7_2k.jsonl")
    p2.add_argument("--per-prompt", type=int, default=3)
    p2.add_argument("--count-budget", type=int, default=500)
    p2.add_argument("--total", type=int, default=2000)
    p2.add_argument("--seed", type=int, default=0)
    p2.set_defaults(func=cmd_build)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
