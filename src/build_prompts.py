#!/usr/bin/env python3
"""生成训练用中文可验证约束 prompt（默认 3000 条，1–3 个约束）。

与测试集共用约束定义，但模板与参数独立采样；训练回答由模型生成后过滤。
输出：data/generated/prompts_3k.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.zh_data import TOPICS

TYPES = [
    "length",
    "keyword",
    "forbidden",
    "format",
    "count",
    "paragraphs",
    "start",
    "end",
    "language",
    "case",
    "punctuation",
    "nth_paragraph_start",
    "position",
    "list",
    "title",
    "no_repeat",
]

PREFIXES = ["首先，", "在我看来，", "简单来说，", "先说结论：", "需要强调的是，"]
SUFFIXES = ["谢谢。", "以上。", "这就是我的看法。", "希望能帮到你。", "欢迎继续交流。"]
PHRASES = ["其次，", "另一方面，", "更重要的是，", "与此同时，", "进一步说，"]
BAD_WORDS = ["非常", "其实", "然后", "因为", "所以", "但是"]


def _topic(rng: random.Random) -> dict:
    return rng.choice(TOPICS)


def sample_constraint(typ: str, rng: random.Random, topic: dict) -> dict:
    if typ == "length":
        v = rng.randrange(3)
        if v == 0:
            lo = rng.choice([60, 80, 100, 120])
            return {"type": "length", "min": lo, "max": lo + rng.choice([20, 40, 60])}
        if v == 1:
            return {"type": "length", "min": rng.choice([50, 60, 80, 100])}
        return {"type": "length", "max": rng.choice([80, 100, 120, 150])}
    if typ == "keyword":
        kws = topic["kw"]
        words = rng.sample(kws, 2)
        mode = rng.choice(["all", "any"])
        if mode == "any":
            words = words + [rng.choice(["生活", "日常", "变化"])]
        return {"type": "keyword", "words": words, "mode": mode}
    if typ == "forbidden":
        words = [topic["bad"]]
        if rng.random() < 0.5:
            words.append(rng.choice(BAD_WORDS))
        return {"type": "forbidden", "words": words}
    if typ == "format":
        if rng.random() < 0.5:
            return {
                "type": "format",
                "format": "json",
                "schema": {
                    "type": "object",
                    "required": ["名称", "数量"],
                    "properties": {"名称": {"type": "string"}, "数量": {"type": "integer"}},
                },
            }
        return {
            "type": "format",
            "format": "json",
            "schema": {
                "type": "object",
                "required": ["主题", "要点"],
                "properties": {
                    "主题": {"type": "string"},
                    "要点": {"type": "array", "minItems": 2, "items": {"type": "string"}},
                },
            },
        }
    if typ == "count":
        if rng.random() < 0.6:
            return {"type": "count", "unit": "sentence", "expected": rng.choice([3, 4, 5, 6])}
        return {"type": "count", "unit": "paragraph", "expected": rng.choice([2, 3, 4])}
    if typ == "paragraphs":
        return {"type": "paragraphs", "n": rng.choice([2, 3, 4])}
    if typ == "start":
        return {"type": "start", "text": rng.choice(PREFIXES)}
    if typ == "end":
        return {"type": "end", "text": rng.choice(SUFFIXES)}
    if typ == "language":
        return {"type": "language", "lang": "zh"}
    if typ == "case":
        return {"type": "case", "mode": rng.choice(["upper", "lower"])}
    if typ == "punctuation":
        return {"type": "punctuation", "mark": rng.choice(["！", "？"]), "min": rng.choice([2, 3])}
    if typ == "nth_paragraph_start":
        return {"type": "nth_paragraph_start", "n": 2, "text": rng.choice(PHRASES)}
    if typ == "position":
        return {
            "type": "position",
            "word": rng.choice(topic["kw"]),
            "position": rng.choice(["first_sentence", "last_sentence"]),
        }
    if typ == "list":
        return {
            "type": "list",
            "marker": rng.choice(["ordered", "unordered"]),
            "min_items": rng.choice([3, 4, 5]),
        }
    if typ == "title":
        return {"type": "title", "prefix": "# "}
    if typ == "no_repeat":
        return {"type": "no_repeat", "ngram": 4, "max_repeat": 1}
    raise ValueError(typ)


def clause(c: dict, topic: dict) -> str:
    typ = c["type"]
    if typ == "length":
        if "min" in c and "max" in c:
            return f"字数在 {c['min']} 到 {c['max']} 字之间"
        if "min" in c:
            return f"不少于 {c['min']} 字"
        return f"不超过 {c['max']} 字"
    if typ == "keyword":
        words = "”“".join(c["words"])
        if c.get("mode") == "any":
            return f"至少提到“{words}”中的一个"
        return f"必须包含“{words}”"
    if typ == "forbidden":
        if len(c["words"]) == 1:
            return f"不要使用“{c['words'][0]}”"
        return f"避免出现“{c['words'][0]}”和“{c['words'][1]}”"
    if typ == "format":
        schema = c["schema"]
        if "名称" in schema.get("properties", {}):
            return "以 JSON 对象输出，必须包含字符串字段“名称”和整数字段“数量”，不要输出 JSON 以外的内容"
        return "用 JSON 总结，字段“主题”为字符串，“要点”为至少两个字符串组成的数组，不要输出 JSON 以外的内容"
    if typ == "count":
        if c["unit"] == "sentence":
            return f"用正好 {c['expected']} 句话"
        return f"用 {c['expected']} 段"
    if typ == "paragraphs":
        return f"分 {c['n']} 段，段落之间空一行"
    if typ == "start":
        return f"以“{c['text']}”开头"
    if typ == "end":
        return f"以“{c['text']}”结尾"
    if typ == "language":
        return "用中文回答，不要整段使用英文"
    if typ == "case":
        return "所有英文字母都用大写" if c["mode"] == "upper" else "所有英文字母都用小写"
    if typ == "punctuation":
        return f"至少使用 {c['min']} 个“{c['mark']}”"
    if typ == "nth_paragraph_start":
        return f"第二段以“{c['text']}”开头"
    if typ == "position":
        where = "第一句" if c["position"] == "first_sentence" else "最后一句"
        return f"{where}必须包含“{c['word']}”"
    if typ == "list":
        style = "有序列表" if c["marker"] == "ordered" else "无序列表"
        return f"用{style}列出至少 {c['min_items']} 项"
    if typ == "title":
        return "第一行用 Markdown 一级标题（以“# ”开头）"
    if typ == "no_repeat":
        return "避免重复使用相同的四字短语"
    raise ValueError(typ)


BASES = [
    "请写一段关于{t}的文字",
    "介绍{t}",
    "谈谈你对{t}的看法",
    "请围绕{t}写几句话",
    "写一篇关于{t}的短文",
    "请描述{t}",
]


def build(n: int, seed: int, exclude: set[str] | None = None) -> list[dict]:
    exclude = exclude or set()
    rng = random.Random(seed)
    items: list[dict] = []
    seen: set[str] = set()
    tries = 0
    while len(items) < n and tries < n * 20:
        tries += 1
        topic = _topic(rng)
        r = rng.random()
        k = 1 if r < 0.7 else (2 if r < 0.95 else 3)
        types = rng.sample(TYPES, k)
        if "nth_paragraph_start" in types and k == 3:
            types = types[:2]
        # format/case/language 与其它约束组合难度过高，单独成题
        if any(t in ("format", "case", "language") for t in types) and k > 1:
            types = [rng.choice(["format", "case", "language"])]
        constraints = [sample_constraint(t, rng, topic) for t in types]
        # nth_paragraph_start 需要同时约束段落数
        if any(c["type"] == "nth_paragraph_start" for c in constraints):
            if not any(c["type"] == "paragraphs" for c in constraints):
                constraints.append({"type": "paragraphs", "n": 3})
        clauses = [clause(c, topic) for c in constraints]
        base = rng.choice(BASES).format(t=topic["zh"])
        prompt = base + "，" + "，".join(clauses) + "。"
        if prompt in seen:
            continue
        if prompt in exclude:
            continue
        seen.add(prompt)
        items.append({"id": f"tr-{len(items) + 1:04d}", "prompt": prompt, "constraints": constraints})
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/generated/prompts_3k.jsonl")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    tests = set()
    test_path = Path("data/zh_test/zh_test.jsonl")
    if test_path.exists():
        tests = {json.loads(line)["prompt"] for line in test_path.open(encoding="utf-8")}

    items = build(args.n, args.seed, tests)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    overlap = len(tests & {item["prompt"] for item in items})
    types = Counter(c["type"] for item in items for c in item["constraints"])
    print(f"wrote {len(items)} to {out}; unique={len({i['prompt'] for i in items})}; test_overlap={overlap}")
    print("k:", Counter(len(i["constraints"]) for i in items))
    print("types:", dict(sorted(types.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
