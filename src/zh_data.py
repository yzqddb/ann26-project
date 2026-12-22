#!/usr/bin/env python3
"""生成中文可验证约束测试集（v0，240 条，16 类 × 15 条）。

测试集只含 prompt 与 constraints；response 由模型生成后回填。
训练集会复用 TOPICS 与模板族，但使用不同参数、不同 seed，并避开测试集的
(topic, 模板) 组合，降低模板泄漏。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

TOPICS = [
    {"zh": "春天", "en": "spring", "kw": ["春天", "花朵", "温暖"], "bad": "冬天"},
    {"zh": "故乡", "en": "hometown", "kw": ["故乡", "记忆", "亲人"], "bad": "城市"},
    {"zh": "人工智能", "en": "artificial intelligence", "kw": ["人工智能", "效率", "未来"], "bad": "落后"},
    {"zh": "城市交通", "en": "urban traffic", "kw": ["交通", "拥堵", "地铁"], "bad": "畅通"},
    {"zh": "读书", "en": "reading", "kw": ["读书", "知识", "思考"], "bad": "无知"},
    {"zh": "旅行", "en": "travel", "kw": ["旅行", "风景", "见闻"], "bad": "宅家"},
    {"zh": "健康饮食", "en": "healthy diet", "kw": ["饮食", "营养", "健康"], "bad": "垃圾食品"},
    {"zh": "四季", "en": "four seasons", "kw": ["四季", "变化", "景色"], "bad": "单调"},
    {"zh": "河流", "en": "river", "kw": ["河流", "水草", "岸边"], "bad": "干涸"},
    {"zh": "大学生活", "en": "college life", "kw": ["大学", "课程", "社团"], "bad": "枯燥"},
    {"zh": "互联网", "en": "the Internet", "kw": ["互联网", "信息", "连接"], "bad": "断网"},
    {"zh": "传统节日", "en": "traditional festivals", "kw": ["节日", "习俗", "团圆"], "bad": "冷清"},
    {"zh": "环境保护", "en": "environmental protection", "kw": ["环境", "保护", "行动"], "bad": "污染"},
    {"zh": "音乐", "en": "music", "kw": ["音乐", "旋律", "情绪"], "bad": "噪音"},
    {"zh": "运动", "en": "sports", "kw": ["运动", "坚持", "体能"], "bad": "懒惰"},
    {"zh": "友谊", "en": "friendship", "kw": ["友谊", "陪伴", "信任"], "bad": "背叛"},
]


def _topic(i: int) -> dict:
    return TOPICS[i % len(TOPICS)]


def gen_length(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    v = i % 3
    if v == 0:
        lo = 80 + (i % 3) * 20
        hi = lo + 40
        return f"请写一段介绍“{t['zh']}”的文字，字数在 {lo} 到 {hi} 字之间。", [
            {"type": "length", "min": lo, "max": hi}
        ]
    if v == 1:
        n = 60 + (i % 4) * 20
        return f"写一篇关于{t['zh']}的短文，不少于 {n} 字。", [{"type": "length", "min": n}]
    n = 80 + (i % 4) * 20
    return f"用不超过 {n} 字介绍{t['zh']}。", [{"type": "length", "max": n}]


def gen_keyword(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    kws = t["kw"]
    if i % 2 == 0:
        return (
            f"请写一段介绍“{t['zh']}”的话，必须同时包含“{kws[0]}”和“{kws[1]}”。",
            [{"type": "keyword", "words": [kws[0], kws[1]], "mode": "all"}],
        )
    words = [kws[0], kws[2], "生活"]
    return (
        f"请围绕“{t['zh']}”写几句话，至少提到“{words[0]}”“{words[1]}”“{words[2]}”中的一个。",
        [{"type": "keyword", "words": words, "mode": "any"}],
    )


def gen_forbidden(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    if i % 2 == 0:
        return f"介绍{t['zh']}，但不要使用“{t['bad']}”这个词。", [
            {"type": "forbidden", "words": [t["bad"]]}
        ]
    bads = [t["bad"], "非常"]
    return f"写一段关于{t['zh']}的文字，避免出现“{bads[0]}”和“{bads[1]}”。", [
        {"type": "forbidden", "words": bads}
    ]


def gen_format(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    if i % 2 == 0:
        schema = {
            "type": "object",
            "required": ["名称", "数量"],
            "properties": {"名称": {"type": "string"}, "数量": {"type": "integer"}},
        }
        return (
            f"请以 JSON 对象输出关于{t['zh']}的信息，必须包含字符串字段“名称”和整数字段“数量”，不要输出 JSON 以外的内容。",
            [{"type": "format", "format": "json", "schema": schema}],
        )
    schema = {
        "type": "object",
        "required": ["主题", "要点"],
        "properties": {
            "主题": {"type": "string"},
            "要点": {"type": "array", "minItems": 2, "items": {"type": "string"}},
        },
    }
    return (
        f"请用 JSON 总结“{t['zh']}”，字段“主题”为字符串，“要点”为至少两个字符串组成的数组，不要输出 JSON 以外的内容。",
        [{"type": "format", "format": "json", "schema": schema}],
    )


def gen_count(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    if i % 3 != 2:
        n = 3 + i % 4
        return f"请用正好 {n} 句话介绍{t['zh']}。", [
            {"type": "count", "unit": "sentence", "expected": n}
        ]
    n = 2 + i % 3
    return f"请用 {n} 段介绍{t['zh']}。", [
        {"type": "count", "unit": "paragraph", "expected": n}
    ]


def gen_paragraphs(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    n = 2 + i % 3
    return f"请分 {n} 段介绍{t['zh']}，段落之间空一行。", [{"type": "paragraphs", "n": n}]


def gen_start(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    prefixes = ["首先，", "在我看来，", "简单来说，", "先说结论：", "需要强调的是，"]
    p = prefixes[i % len(prefixes)]
    return f"请以“{p}”开头，写一段关于{t['zh']}的话。", [{"type": "start", "text": p}]


def gen_end(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    suffixes = ["谢谢。", "以上。", "这就是我的看法。", "希望能帮到你。", "欢迎继续交流。"]
    s = suffixes[i % len(suffixes)]
    return f"请以“{s}”结尾，写一段关于{t['zh']}的话。", [{"type": "end", "text": s}]


def gen_language(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    return (
        f"请用中文解释“{t['en']}”这个概念，不要整段使用英文。",
        [{"type": "language", "lang": "zh"}],
    )


def gen_case(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    if i % 2 == 0:
        return f"请写一句关于{t['zh']}的英文宣传语，所有字母都用大写。", [
            {"type": "case", "mode": "upper"}
        ]
    return f"写一句关于{t['zh']}的英文口号，所有字母都用小写。", [
        {"type": "case", "mode": "lower"}
    ]


def gen_punctuation(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    if i % 2 == 0:
        n = 3
        return f"写一段推荐{t['zh']}的话，至少使用 {n} 个感叹号。", [
            {"type": "punctuation", "mark": "！", "min": n}
        ]
    n = 2
    return f"写一段关于{t['zh']}的思考，至少提出 {n} 个问题（用问号）。", [
        {"type": "punctuation", "mark": "？", "min": n}
    ]


def gen_nth_paragraph_start(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    phrases = ["其次，", "另一方面，", "更重要的是，", "与此同时，"]
    p = phrases[i % len(phrases)]
    return (
        f"请写三段关于{t['zh']}的文字，第二段以“{p}”开头，段落之间空一行。",
        [{"type": "nth_paragraph_start", "n": 2, "text": p}, {"type": "paragraphs", "n": 3}],
    )


def gen_position(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    word = t["kw"][0]
    if i % 2 == 0:
        return f"请写两句话介绍{t['zh']}，第一句必须包含“{word}”。", [
            {"type": "position", "word": word, "position": "first_sentence"},
            {"type": "count", "unit": "sentence", "expected": 2},
        ]
    return f"请写两句话评价{t['zh']}，最后一句必须包含“{word}”。", [
        {"type": "position", "word": word, "position": "last_sentence"},
        {"type": "count", "unit": "sentence", "expected": 2},
    ]


def gen_list(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    if i % 2 == 0:
        n = 5
        return f"请用有序列表列出 {n} 个与{t['zh']}相关的事物。", [
            {"type": "list", "marker": "ordered", "min_items": n}
        ]
    n = 4
    return f"请用无序列表列出 {n} 个与{t['zh']}相关的建议。", [
        {"type": "list", "marker": "unordered", "min_items": n}
    ]


def gen_title(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    return (
        f"请写一篇关于{t['zh']}的短文，第一行用 Markdown 一级标题（以“# ”开头）。",
        [{"type": "title", "prefix": "# "}],
    )


def gen_no_repeat(i: int) -> tuple[str, list[dict]]:
    t = _topic(i)
    return (
        f"请写一段关于{t['zh']}的话，避免重复使用相同的四字短语。",
        [{"type": "no_repeat", "ngram": 4, "max_repeat": 1}],
    )


GENERATORS = [
    ("length", gen_length),
    ("keyword", gen_keyword),
    ("forbidden", gen_forbidden),
    ("format", gen_format),
    ("count", gen_count),
    ("paragraphs", gen_paragraphs),
    ("start", gen_start),
    ("end", gen_end),
    ("language", gen_language),
    ("case", gen_case),
    ("punctuation", gen_punctuation),
    ("nth_paragraph_start", gen_nth_paragraph_start),
    ("position", gen_position),
    ("list", gen_list),
    ("title", gen_title),
    ("no_repeat", gen_no_repeat),
]


def build_zh_test(n_per_type: int = 15, seed: int = 20261214) -> list[dict]:
    items: list[dict] = []
    for typ, gen in GENERATORS:
        for i in range(n_per_type):
            prompt, constraints = gen(i)
            items.append(
                {
                    "id": f"zh-{len(items) + 1:04d}",
                    "type": typ,
                    "prompt": prompt,
                    "constraints": constraints,
                }
            )
    rng = random.Random(seed)
    rng.shuffle(items)
    for idx, item in enumerate(items, 1):
        item["id"] = f"zh-{idx:04d}"
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="生成中文可验证约束测试集")
    ap.add_argument("--out", default="data/zh_test/zh_test.jsonl")
    ap.add_argument("--n-per-type", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    items = build_zh_test(args.n_per_type, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    counts = Counter(item["type"] for item in items)
    print(f"wrote {len(items)} items to {out}")
    print("by_type:", dict(sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
