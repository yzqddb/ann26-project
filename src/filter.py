#!/usr/bin/env python3
"""对模型自生成候选回答做 v2 严格过滤，并构造四组对齐数据集。

输入：src.generate 产出的 JSONL（含 id / prompt / constraints / response / sample_idx）。
输出：
  1. --sft-out (E2_v2)：从随机打乱的至少 1 条 strict 通过的 prompt 中取 N 条，每题严格 1 条通过回答；
  2. --raw-out (E5_v2)：从随机打乱的**全部** prompt 中无条件取 N 条的 sample_idx=0（真无过滤，不做预筛）；
  3. --dpo-out (E_DPO)：从所有混合结果 prompt（同时存在 strict=True 与 strict=False）中，
     每题严格采样 1 对 (chosen, rejected)；
  4. --hard-sft-out (E2_hard)：与 --dpo-out 完全相同的 M 条混合结果 prompt，仅取其 chosen 回答做 SFT 对照。
  5. --report：详细诊断统计（含 prompts_no_strict 按类型流失率、sft/raw 重叠率、各集长度统计）。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.checker import check_item


def _len_stats(texts: list[str]) -> dict:
    if not texts:
        return {"n": 0, "mean": 0.0, "p50": 0, "p90": 0}
    ls = sorted(len(t) for t in texts)
    return {
        "n": len(ls),
        "mean": round(sum(ls) / len(ls), 1),
        "p50": ls[len(ls) // 2],
        "p90": ls[int(len(ls) * 0.9)],
    }


def _to_sft_row(r: dict) -> dict:
    return {
        "id": r["id"],
        "prompt": r["prompt"],
        "constraints": r["constraints"],
        "messages": [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["response"]},
        ],
    }


def _write_jsonl(path: str, rows: list[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="v2 候选过滤与 E2/E5/E2_hard/DPO 数据构造")
    ap.add_argument("--input", required=True)
    ap.add_argument("--sft-out", default="data/generated/sft_v2_1600.jsonl")
    ap.add_argument("--raw-out", default="data/generated/raw_v2_1600.jsonl")
    ap.add_argument("--hard-sft-out", default="data/generated/hard_sft_v2.jsonl")
    ap.add_argument("--dpo-out", default="data/generated/dpo_v2.jsonl")
    ap.add_argument("--report", default="data/generated/filter_report_v2.json")
    ap.add_argument("--version", choices=["v1.1", "v2"], default="v2")
    ap.add_argument("--n", type=int, default=1600, help="E2_v2 与 E5_v2 的唯一 prompt 数量")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    groups: dict[str, list[dict]] = defaultdict(list)
    with Path(args.input).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            groups[str(row["id"])].append(row)

    all_ids = sorted(groups.keys())
    rng = random.Random(args.seed)
    rng.shuffle(all_ids)

    stats = Counter()
    type_stats: dict[str, Counter] = defaultdict(Counter)
    no_strict_by_type: Counter[str] = Counter()
    total_by_type: Counter[str] = Counter()

    pass_pool: list[dict] = []
    raw_pool: list[tuple[dict, bool]] = []
    mixed_pairs: list[tuple[dict, dict]] = []

    for rid in all_ids:
        rows = sorted(groups[rid], key=lambda r: int(r.get("sample_idx", 0)))
        checked = [(r, check_item(r, version=args.version)) for r in rows]
        for c in rows[0].get("constraints", []):
            total_by_type[c["type"]] += 1

        for _, c in checked:
            stats["candidates"] += 1
            if c["strict"]:
                stats["strict_pass"] += 1
            if c["loose"]:
                stats["loose_pass"] += 1
            for cr in c["constraints"]:
                type_stats[cr["type"]]["n"] += 1
                type_stats[cr["type"]]["strict"] += int(cr["strict"])
                type_stats[cr["type"]]["loose"] += int(cr["loose"])

        # 无条件收入 raw_pool（取 sample_idx=0，不做任何通过预筛）
        raw_pool.append((checked[0][0], checked[0][1]["strict"]))

        passes = [r for r, c in checked if c["strict"]]
        fails = [r for r, c in checked if not c["strict"]]

        if not passes:
            stats["prompts_no_strict"] += 1
            for c in rows[0].get("constraints", []):
                no_strict_by_type[c["type"]] += 1
            continue

        # 每题严格 1 条通过回答（从通过候选中随机取 1 条，降低固定偏置）
        chosen_sft = rng.choice(passes)
        pass_pool.append(chosen_sft)

        if fails:
            # 混合结果题：每题严格 1 对 (chosen, rejected)，保证与 E2_hard 1:1 对齐
            chosen_dpo = rng.choice(passes)
            rejected_dpo = rng.choice(fails)
            mixed_pairs.append((chosen_dpo, rejected_dpo))

    if len(pass_pool) < args.n:
        print(
            f"WARNING: only {len(pass_pool)} passing unique prompts < requested --n {args.n}; "
            f"capping both E2 and E5 to {len(pass_pool)} for strict parity."
        )
        eff_n = len(pass_pool)
    else:
        eff_n = args.n

    sft_rows = [_to_sft_row(r) for r in pass_pool[:eff_n]]
    raw_slice = raw_pool[:eff_n]
    raw_rows = [_to_sft_row(r) for r, _ in raw_slice]
    raw_strict_pass = sum(int(ok) for _, ok in raw_slice)

    hard_sft_rows = [_to_sft_row(ch) for ch, _ in mixed_pairs]
    dpo_rows = [
        {
            "id": ch["id"],
            "prompt": [{"role": "user", "content": ch["prompt"]}],
            "chosen": [{"role": "assistant", "content": ch["response"]}],
            "rejected": [{"role": "assistant", "content": rj["response"]}],
            "constraints": ch["constraints"],
        }
        for ch, rj in mixed_pairs
    ]

    _write_jsonl(args.sft_out, sft_rows)
    _write_jsonl(args.raw_out, raw_rows)
    _write_jsonl(args.hard_sft_out, hard_sft_rows)
    _write_jsonl(args.dpo_out, dpo_rows)

    sft_set = {(r["prompt"], r["messages"][-1]["content"]) for r in sft_rows}
    raw_set = {(r["prompt"], r["messages"][-1]["content"]) for r in raw_rows}
    overlap = len(sft_set & raw_set)

    by_type = {
        t: {
            "n": c["n"],
            "strict_acc": round(c["strict"] / c["n"], 4) if c["n"] else 0.0,
            "loose_acc": round(c["loose"] / c["n"], 4) if c["n"] else 0.0,
            "no_strict_prompt_rate": round(no_strict_by_type[t] / max(1, total_by_type[t]), 4),
        }
        for t, c in sorted(type_stats.items())
    }

    report = {
        "version": args.version,
        "seed": args.seed,
        "prompts_total": len(all_ids),
        "candidates": stats["candidates"],
        "strict_candidate_acc": round(stats["strict_pass"] / max(1, stats["candidates"]), 4),
        "loose_candidate_acc": round(stats["loose_pass"] / max(1, stats["candidates"]), 4),
        "prompts_no_strict": stats["prompts_no_strict"],
        "prompts_no_strict_rate": round(stats["prompts_no_strict"] / max(1, len(all_ids)), 4),
        "sft_n": len(sft_rows),
        "raw_n": len(raw_rows),
        "raw_strict_acc": round(raw_strict_pass / max(1, len(raw_rows)), 4),
        "sft_raw_exact_overlap": overlap,
        "sft_raw_overlap_rate": round(overlap / max(1, eff_n), 4),
        "mixed_dpo_pairs": len(dpo_rows),
        "hard_sft_n": len(hard_sft_rows),
        "lengths": {
            "sft": _len_stats([r["messages"][-1]["content"] for r in sft_rows]),
            "raw": _len_stats([r["messages"][-1]["content"] for r in raw_rows]),
            "hard_sft": _len_stats([r["messages"][-1]["content"] for r in hard_sft_rows]),
            "dpo_chosen": _len_stats([r["chosen"][0]["content"] for r in dpo_rows]),
            "dpo_rejected": _len_stats([r["rejected"][0]["content"] for r in dpo_rows]),
        },
        "by_type": by_type,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
