#!/usr/bin/env python3
"""v2 统计检验与质量诊断脚本：exact McNemar + 20k 配对 bootstrap（支持单 seed 与多 seed 逐题均值）+ distinct-4 + 长度漂移。"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def load_judged(path: str) -> dict[str, dict]:
    res: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                res[str(r["id"])] = r
    return res


def exact_mcnemar_p(b: int, c: int) -> float:
    """双侧精确 McNemar 检验（二项检验，b=A对B错，c=A错B对）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for Binomial(n, 0.5)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * p_one)


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    mean_d = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean_d * 100.0, lo * 100.0, hi * 100.0


def distinct_n(texts: list[str], n: int = 4) -> float:
    grams: list[str] = []
    for t in texts:
        seq = "".join(CJK_RE.findall(t))
        for i in range(max(0, len(seq) - n + 1)):
            grams.append(seq[i : i + n])
    return len(set(grams)) / max(1, len(grams))


def compare_groups(
    paths_a: list[str], paths_b: list[str], key: str = "strict", n_boot: int = 20000
) -> dict:
    runs_a = [load_judged(p) for p in paths_a]
    runs_b = [load_judged(p) for p in paths_b]
    ids = sorted(set(runs_a[0].keys()) & set(runs_b[0].keys()))

    scores_a = [sum(int(r[i][key]) for i in ids) / len(ids) * 100.0 for r in runs_a]
    scores_b = [sum(int(r[i][key]) for i in ids) / len(ids) * 100.0 for r in runs_b]

    # 跨 seed 时按题取均值后做配对 bootstrap（绝不把 K*N 当独立样本）
    diffs = []
    b_disc = c_disc = 0
    for i in ids:
        ya = sum(int(r[i][key]) for r in runs_a) / len(runs_a)
        yb = sum(int(r[i][key]) for r in runs_b) / len(runs_b)
        diffs.append(ya - yb)
        if len(runs_a) == 1 and len(runs_b) == 1:
            if ya == 1 and yb == 0:
                b_disc += 1
            elif ya == 0 and yb == 1:
                c_disc += 1

    mean_d, lo, hi = paired_bootstrap_ci(diffs, n_boot=n_boot)
    out = {
        "n_prompts": len(ids),
        "metric": key,
        "a_seeds": [round(s, 2) for s in scores_a],
        "b_seeds": [round(s, 2) for s in scores_b],
        "a_mean": round(sum(scores_a) / len(scores_a), 2),
        "b_mean": round(sum(scores_b) / len(scores_b), 2),
        "delta_pt": round(mean_d, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
    }
    if len(runs_a) == 1 and len(runs_b) == 1:
        out["mcnemar_b_c"] = [b_disc, c_disc]
        out["mcnemar_p"] = round(exact_mcnemar_p(b_disc, c_disc), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True, help="组 A 的 judged JSONL（1 或多个 seed）")
    ap.add_argument("--b", nargs="+", required=True, help="组 B 的 judged JSONL（1 或多个 seed）")
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    out = {
        "strict": compare_groups(args.a, args.b, "strict", args.n_boot),
        "loose": compare_groups(args.a, args.b, "loose", args.n_boot),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
