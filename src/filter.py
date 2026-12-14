#!/usr/bin/env python3
"""对模型自生成回答做严格过滤，构造 SFT 数据与无过滤对照。

输入：src.generate 产出的 JSONL（含 constraints / response / sample_idx）。
输出：
  - sft_2k.jsonl：每个 prompt 取第一条严格通过的回答，最多 n 条；
  - raw_2k.jsonl：与 sft_2k 相同的 prompt，取 sample_idx=0 的原始回答（不过滤），
    用于 E5 对照。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.checker import check_item


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--sft-out", default="data/generated/sft_2k.jsonl")
    ap.add_argument("--raw-out", default="data/generated/raw_2k.jsonl")
    ap.add_argument("--report", default="data/generated/filter_report.json")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    groups: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    with Path(args.input).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = row["id"]
            if rid not in groups:
                order.append(rid)
            groups[rid].append(row)

    sft, raw = [], []
    stats = Counter()
    type_stats: dict[str, Counter] = defaultdict(Counter)
    for rid in order:
        rows = sorted(groups[rid], key=lambda r: r.get("sample_idx", 0))
        checked = [(r, check_item(r)) for r in rows]
        for r, c in checked:
            stats["candidates"] += 1
            if c["strict"]:
                stats["strict_pass"] += 1
            if c["loose"]:
                stats["loose_pass"] += 1
            for cr in c["constraints"]:
                type_stats[cr["type"]]["n"] += 1
                type_stats[cr["type"]]["strict"] += int(cr["strict"])
                type_stats[cr["type"]]["loose"] += int(cr["loose"])
        if len(sft) >= args.n:
            continue
        chosen = next(((r, c) for r, c in checked if c["strict"]), None)
        if chosen is None:
            stats["prompts_no_strict"] += 1
            continue
        r, _ = chosen
        first = rows[0]
        sft.append(
            {
                "id": rid,
                "prompt": r["prompt"],
                "constraints": r["constraints"],
                "messages": [
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["response"]},
                ],
            }
        )
        raw.append(
            {
                "id": rid,
                "prompt": first["prompt"],
                "constraints": first["constraints"],
                "messages": [
                    {"role": "user", "content": first["prompt"]},
                    {"role": "assistant", "content": first["response"]},
                ],
            }
        )

    for path, rows in ((args.sft_out, sft), (args.raw_out, raw)):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_type = {
        t: {
            "n": c["n"],
            "strict_acc": c["strict"] / c["n"] if c["n"] else 0.0,
            "loose_acc": c["loose"] / c["n"] if c["n"] else 0.0,
        }
        for t, c in sorted(type_stats.items())
    }
    report = {
        "prompts": len(order),
        "candidates": stats["candidates"],
        "unique_sft": len(sft),
        "strict_candidate_acc": stats["strict_pass"] / max(1, stats["candidates"]),
        "loose_candidate_acc": stats["loose_pass"] / max(1, stats["candidates"]),
        "by_type": by_type,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote {len(sft)} sft rows, {len(raw)} raw rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
