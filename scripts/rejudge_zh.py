#!/usr/bin/env python3
"""用当前 zh_test 约束重新判定已缓存的模型输出（无需重新生成）。

用法：
  python scripts/rejudge_zh.py E0 /data/outputs/zh_e0.jsonl /data/outputs/zh_e0
  python scripts/rejudge_zh.py E2 /data/outputs/e2_eval/zh.jsonl /data/outputs/e2_eval
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checker import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEST = {
    r["id"]: r
    for r in (json.loads(line) for line in (ROOT / "data/zh_test/zh_test.jsonl").open(encoding="utf-8"))
}


def main() -> None:
    tag, src, out_prefix = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    rows = [json.loads(line) for line in src.open(encoding="utf-8")]
    for r in rows:
        r["constraints"] = TEST[r["id"]]["constraints"]
    out, report = evaluate(rows)
    (out_prefix.parent / f"{out_prefix.name}_judged.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8"
    )
    (out_prefix.parent / f"{out_prefix.name}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(tag, "n=", report["n"], "strict=", round(report["strict_acc"] * 100, 2), "loose=", round(report["loose_acc"] * 100, 2))


if __name__ == "__main__":
    main()
