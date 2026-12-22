#!/usr/bin/env python3
"""生成 v2 训练用中文可验证约束 prompt（默认 2400 条，1–3 个约束，带显式冲突校验）。

改进点（相对 v0 build_prompts.py）：
1. 48 个独立中文主题池（与 zh-test-ood 严格零重叠）；
2. 扩大起止短语、段落衔接词、禁用词和 6 种 JSON Schema 池；
3. count(sentence) 覆盖 [1, 2, 3, 4, 5, 6]（补齐 expected=2），count(paragraph) 明确写明空行分段；
4. position 始终绑定 >=3 句约束，case 明确要求英文句子；
5. 显式硬编码冲突互斥表 + 参数范围合法性校验 + forbidden 子串碰撞检查；
6. 提高 2–3 约束组合比例（40% 单约束 / 45% 双约束 / 15% 三约束），增强基座区分度与 DPO 正负对产出。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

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

# 48 个训练主题（严格不与 zh-test-ood 的 30 个主题重叠）
TRAIN_TOPICS: list[dict] = [
    {"zh": "清晨散步", "en": "morning walk", "kw": ["清晨", "空气", "步伐"], "bad": "熬夜"},
    {"zh": "二手书店", "en": "secondhand bookstore", "kw": ["书店", "旧书", "纸香"], "bad": "电子"},
    {"zh": "骑行通勤", "en": "bike commuting", "kw": ["骑行", "路线", "低碳"], "bad": "尾气"},
    {"zh": "阳台种菜", "en": "balcony gardening", "kw": ["阳台", "泥土", "嫩芽"], "bad": "荒废"},
    {"zh": "手冲咖啡", "en": "pour-over coffee", "kw": ["咖啡", "水温", "香气"], "bad": "速溶"},
    {"zh": "深夜食堂", "en": "late-night diner", "kw": ["烟火", "热汤", "食客"], "bad": "冰冷"},
    {"zh": "雨天听歌", "en": "listening to music on a rainy day", "kw": ["雨声", "耳机", "心情"], "bad": "晴朗"},
    {"zh": "博物馆游览", "en": "visiting a museum", "kw": ["展品", "历史", "讲解"], "bad": "敷衍"},
    {"zh": "菜市场", "en": "wet market", "kw": ["摊位", "新鲜", "吆喝"], "bad": "冷清"},
    {"zh": "徒步", "en": "hiking", "kw": ["山路", "风景", "补给"], "bad": "放弃"},
    {"zh": "养猫", "en": "keeping a cat", "kw": ["猫咪", "陪伴", "习惯"], "bad": "厌烦"},
    {"zh": "泡温泉", "en": "hot spring", "kw": ["温泉", "雾气", "放松"], "bad": "寒冷"},
    {"zh": "写日记", "en": "keeping a diary", "kw": ["记录", "日常", "回顾"], "bad": "遗忘"},
    {"zh": "早起", "en": "waking up early", "kw": ["早起", "安静", "计划"], "bad": "拖延"},
    {"zh": "老照片", "en": "old photographs", "kw": ["相片", "岁月", "记忆"], "bad": "模糊"},
    {"zh": "喝茶", "en": "drinking tea", "kw": ["茶香", "闲谈", "慢生活"], "bad": "急躁"},
    {"zh": "街拍", "en": "street photography", "kw": ["镜头", "光影", "瞬间"], "bad": "摆拍"},
    {"zh": "烘焙", "en": "baking", "kw": ["烤箱", "面团", "甜香"], "bad": "焦糊"},
    {"zh": "露营", "en": "camping", "kw": ["帐篷", "星空", "篝火"], "bad": "闷热"},
    {"zh": "自习", "en": "self-study", "kw": ["书桌", "专注", "笔记"], "bad": "喧闹"},
    {"zh": "慢火车", "en": "slow train", "kw": ["车厢", "窗外", "旅途"], "bad": "拥挤"},
    {"zh": "书法", "en": "calligraphy", "kw": ["毛笔", "宣纸", "心静"], "bad": "潦草"},
    {"zh": "做志愿", "en": "volunteering", "kw": ["帮助", "社区", "温暖"], "bad": "冷漠"},
    {"zh": "列清单", "en": "making checklists", "kw": ["清单", "重点", "节奏"], "bad": "混乱"},
    {"zh": "断舍离", "en": "decluttering", "kw": ["整理", "克制", "空间"], "bad": "堆积"},
    {"zh": "弹吉他", "en": "playing guitar", "kw": ["琴弦", "指法", "音色"], "bad": "刺耳"},
    {"zh": "逛公园", "en": "visiting a park", "kw": ["草坪", "树荫", "散心"], "bad": "水泥"},
    {"zh": "做陶艺", "en": "pottery", "kw": ["陶泥", "拉坯", "釉色"], "bad": "粗糙"},
    {"zh": "游泳", "en": "swimming", "kw": ["泳池", "换气", "耐力"], "bad": "偷懒"},
    {"zh": "看话剧", "en": "watching stage drama", "kw": ["舞台", "台词", "共鸣"], "bad": "出戏"},
    {"zh": "赏银杏", "en": "ginkgo viewing", "kw": ["金黄", "落叶", "微风"], "bad": "凋零"},
    {"zh": "看日落", "en": "watching sunset", "kw": ["海浪", "晚霞", "沙滩"], "bad": "阴沉"},
    {"zh": "煲汤", "en": "making soup", "kw": ["火候", "食材", "鲜美"], "bad": "油腻"},
    {"zh": "学外语", "en": "learning a language", "kw": ["词汇", "语感", "开口"], "bad": "畏难"},
    {"zh": "做收纳", "en": "organizing", "kw": ["收纳", "整洁", "清爽"], "bad": "凌乱"},
    {"zh": "看彩虹", "en": "rainbow", "kw": ["雨停", "天空", "色彩"], "bad": "灰暗"},
    {"zh": "逛胡同", "en": "exploring alleys", "kw": ["青砖", "巷口", "人情"], "bad": "拆迁"},
    {"zh": "观鸟", "en": "birdwatching", "kw": ["望远镜", "羽翼", "林间"], "bad": "惊扰"},
    {"zh": "折纸", "en": "origami", "kw": ["纸张", "折痕", "造型"], "bad": "歪斜"},
    {"zh": "独处", "en": "solitude", "kw": ["安静", "思考", "自在"], "bad": "孤单"},
    {"zh": "听播客", "en": "listening to podcasts", "kw": ["节目", "观点", "通勤"], "bad": "无聊"},
    {"zh": "养多肉", "en": "growing succulents", "kw": ["光照", "浇水", "叶片"], "bad": "烂根"},
    {"zh": "打球", "en": "playing badminton", "kw": ["球拍", "配合", "汗水"], "bad": "失误"},
    {"zh": "逛夜市", "en": "night market", "kw": ["摊主", "香气", "热闹"], "bad": "昂贵"},
    {"zh": "拼图", "en": "jigsaw puzzle", "kw": ["碎片", "耐心", "图案"], "bad": "急躁"},
    {"zh": "午睡", "en": "afternoon nap", "kw": ["阳光", "片刻", "精力"], "bad": "疲惫"},
    {"zh": "写手账", "en": "journaling", "kw": ["贴纸", "色彩", "记录"], "bad": "单调"},
    {"zh": "聚餐", "en": "family dinner", "kw": ["饭桌", "笑声", "团聚"], "bad": "疏远"},
]

PREFIXES = [
    "首先，",
    "在我看来，",
    "简单来说，",
    "先说结论：",
    "需要强调的是，",
    "换个角度看，",
    "总体而言，",
    "实话说，",
    "从经验来看，",
    "直白地说，",
    "先抛个观点：",
    "值得留意的是，",
    "如果让我总结，",
    "平心而论，",
    "回顾这些年，",
]

SUFFIXES = [
    "谢谢。",
    "以上。",
    "这就是我的看法。",
    "希望能帮到你。",
    "欢迎继续交流。",
    "供你参考。",
    "仅代表个人体会。",
    "大概就是这样。",
    "祝你顺心。",
    "期待你的反馈。",
    "先聊到这里。",
    "写完收笔。",
    "不妨一试。",
    "以上为简要说明。",
    "感谢阅读。",
]

PHRASES = [
    "其次，",
    "另一方面，",
    "更重要的是，",
    "与此同时，",
    "进一步说，",
    "除此之外，",
    "值得注意的是，",
    "再往下看，",
    "相比之下，",
    "具体来说，",
    "不过话说回来，",
    "从细节来看，",
]

BAD_WORDS = ["非常", "其实", "然后", "因为", "所以", "但是", "特别", "感觉", "应该", "可能", "绝对", "总是"]

JSON_SCHEMAS = [
    (
        "以 JSON 对象输出，必须包含字符串字段“名称”和整数字段“数量”，不要输出 JSON 以外的内容（也不要加 Markdown 代码块围栏）",
        {
            "type": "object",
            "required": ["名称", "数量"],
            "properties": {"名称": {"type": "string"}, "数量": {"type": "integer"}},
        },
    ),
    (
        "用纯 JSON 总结，字段“主题”为字符串，“要点”为至少两个字符串组成的数组，不要输出 JSON 以外的内容（不要加代码块标记）",
        {
            "type": "object",
            "required": ["主题", "要点"],
            "properties": {
                "主题": {"type": "string"},
                "要点": {"type": "array", "minItems": 2, "items": {"type": "string"}},
            },
        },
    ),
    (
        "直接输出 JSON 对象，包含字符串字段“标题”、字符串字段“简介”和布尔字段“推荐”，不要附带代码块标记或额外文字",
        {
            "type": "object",
            "required": ["标题", "简介", "推荐"],
            "properties": {
                "标题": {"type": "string"},
                "简介": {"type": "string"},
                "推荐": {"type": "boolean"},
            },
        },
    ),
    (
        "仅输出一个 JSON 对象，包含字符串字段“场景”、整数字段“评分”（1 到 5）和字符串数组字段“优点”（至少 2 项），不要加 Markdown 代码块",
        {
            "type": "object",
            "required": ["场景", "评分", "优点"],
            "properties": {
                "场景": {"type": "string"},
                "评分": {"type": "integer", "minimum": 1, "maximum": 5},
                "优点": {"type": "array", "minItems": 2, "items": {"type": "string"}},
            },
        },
    ),
    (
        "以纯 JSON 格式返回，包含字符串字段“关键词”和字符串数组字段“建议”（至少 3 条），不要输出 JSON 以外的任何字符",
        {
            "type": "object",
            "required": ["关键词", "建议"],
            "properties": {
                "关键词": {"type": "string"},
                "建议": {"type": "array", "minItems": 3, "items": {"type": "string"}},
            },
        },
    ),
    (
        "只输出合法 JSON，字段包括字符串“对象”、整数“耗时分钟”和字符串“总结”，禁止包含代码块围栏或解释文字",
        {
            "type": "object",
            "required": ["对象", "耗时分钟", "总结"],
            "properties": {
                "对象": {"type": "string"},
                "耗时分钟": {"type": "integer"},
                "总结": {"type": "string"},
            },
        },
    ),
]

# 显式硬冲突互斥表（无向边）
CONFLICT_PAIRS: set[frozenset[str]] = {
    frozenset({"start", "title"}),
    frozenset({"paragraphs", "count_paragraph"}),
    frozenset({"title", "paragraphs"}),
    frozenset({"title", "count_paragraph"}),
    frozenset({"title", "nth_paragraph_start"}),
    frozenset({"end", "position_last"}),
    frozenset({"list", "count_sentence"}),
    frozenset({"list", "paragraphs"}),
    frozenset({"list", "count_paragraph"}),
    frozenset({"list", "nth_paragraph_start"}),
    # held-out 互斥（共享给 zh-test-ood 校验）
    frozenset({"no_digits", "list_ordered"}),
    frozenset({"no_digits", "format"}),
    frozenset({"separator", "paragraphs"}),
    frozenset({"separator", "count_paragraph"}),
    frozenset({"separator", "nth_paragraph_start"}),
    frozenset({"separator", "list"}),
    frozenset({"separator", "format"}),
    frozenset({"no_english", "case"}),
    frozenset({"no_english", "format"}),
}

SOLO_ONLY_TYPES = {"format", "case", "language"}


def _constraint_tags(c: dict) -> set[str]:
    t = c["type"]
    tags = {t}
    if t == "count":
        tags.add(f"count_{c.get('unit', 'sentence')}")
    elif t == "position" and c.get("position") == "last_sentence":
        tags.add("position_last")
    elif t == "list" and c.get("marker") == "ordered":
        tags.add("list_ordered")
    return tags


def validate_constraints(constraints: list[dict], topic: dict | None = None) -> tuple[bool, str]:
    """程序化校验约束组合是否存在硬冲突、参数范围矛盾或禁用词碰撞。"""
    if not constraints:
        return False, "empty constraints"
    types = [c["type"] for c in constraints]
    if len(types) != len(set(types)):
        return False, f"duplicate constraint types: {types}"
    if len(constraints) > 1 and any(t in SOLO_ONLY_TYPES for t in types):
        return False, f"solo-only type combined: {types}"

    all_tags: set[str] = set()
    for c in constraints:
        all_tags |= _constraint_tags(c)
    for pair in CONFLICT_PAIRS:
        if pair.issubset(all_tags):
            return False, f"conflict pair: {sorted(pair)}"

    by_type = {c["type"]: c for c in constraints}

    # no_repeat 避开 4 字及以上主题名（防止正文自然提及两次主题词误杀）
    if "no_repeat" in by_type and topic is not None:
        cjk_topic = "".join(ch for ch in topic["zh"] if "\u4e00" <= ch <= "\u9fff")
        if len(cjk_topic) >= 4:
            return False, f"no_repeat on 4-char topic {topic['zh']!r}"

    # punctuation(min=m) 与 count(sentence) 句数冲突
    if "punctuation" in by_type and "count" in by_type and by_type["count"].get("unit") == "sentence":
        need_mark = by_type["punctuation"].get("min", 1)
        exp_sent = by_type["count"].get("expected")
        if exp_sent is not None and exp_sent < need_mark:
            return False, f"count(sentence={exp_sent}) < punctuation(min={need_mark})"

    # position 若与 count(sentence) 组合，至少 3 句
    if "position" in by_type and "count" in by_type and by_type["count"].get("unit") == "sentence":
        exp_sent = by_type["count"].get("expected")
        if exp_sent is not None and exp_sent < 3:
            return False, f"position with count(sentence={exp_sent} < 3)"

    # length 与 count / paragraphs / list 参数范围相容性
    if "length" in by_type:
        lo = by_type["length"].get("min")
        hi = by_type["length"].get("max")
        if "count" in by_type and by_type["count"].get("unit") == "sentence":
            exp = by_type["count"].get("expected", 3)
            if lo is not None and lo > exp * 45:
                return False, f"length min={lo} too large for {exp} sentences"
            if hi is not None and hi < exp * 18:
                return False, f"length max={hi} too small for {exp} sentences"
        if "paragraphs" in by_type:
            pn = by_type["paragraphs"].get("n", 3)
            if hi is not None and hi < pn * 35:
                return False, f"length max={hi} too small for {pn} paragraphs"
        if "count" in by_type and by_type["count"].get("unit") == "paragraph":
            pn = by_type["count"].get("expected", 3)
            if hi is not None and hi < pn * 35:
                return False, f"length max={hi} too small for {pn} paragraphs"
        if "list" in by_type:
            mi = by_type["list"].get("min_items", 3)
            if hi is not None and hi < mi * 20:
                return False, f"length max={hi} too small for {mi} list items"

    # forbidden 词不得与任何正约束目标串或主题名碰撞
    if "forbidden" in by_type:
        bad_words = by_type["forbidden"]["words"]
        pos_strings: list[str] = []
        if topic is not None:
            pos_strings.append(topic["zh"])
        if "keyword" in by_type:
            pos_strings.extend(by_type["keyword"]["words"])
        for k in ("start", "end", "nth_paragraph_start"):
            if k in by_type:
                pos_strings.append(by_type[k]["text"])
        if "position" in by_type:
            pos_strings.append(by_type["position"]["word"])
        for bw in bad_words:
            for ps in pos_strings:
                if bw and (bw in ps or ps in bw):
                    return False, f"forbidden {bw!r} collides with positive target {ps!r}"

    # no_english 不得搭配含拉丁字母的正约束
    if "no_english" in by_type:
        for k in ("start", "end", "nth_paragraph_start"):
            if k in by_type and any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in by_type[k]["text"]):
                return False, "no_english with latin target"
        if "keyword" in by_type:
            for w in by_type["keyword"]["words"]:
                if any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in w):
                    return False, "no_english with latin keyword"

    return True, "ok"


def sample_constraint(typ: str, rng: random.Random, topic: dict) -> tuple[dict, str]:
    if typ == "length":
        v = rng.randrange(3)
        if v == 0:
            lo = rng.choice([70, 90, 110, 130])
            hi = lo + rng.choice([30, 40, 60])
            c = {"type": "length", "min": lo, "max": hi}
            return c, f"字数控制在 {lo} 到 {hi} 字之间"
        if v == 1:
            lo = rng.choice([60, 80, 100, 120])
            c = {"type": "length", "min": lo}
            return c, f"不少于 {lo} 字"
        hi = rng.choice([90, 110, 130, 160])
        c = {"type": "length", "max": hi}
        return c, f"不超过 {hi} 字"

    if typ == "keyword":
        kws = topic["kw"]
        mode = rng.choice(["all", "any"])
        if mode == "all":
            words = rng.sample(kws, 2)
            c = {"type": "keyword", "words": words, "mode": "all"}
            return c, f"必须同时包含“{words[0]}”和“{words[1]}”"
        words = rng.sample(kws, 2) + [rng.choice(["生活", "体验", "感受"])]
        c = {"type": "keyword", "words": words, "mode": "any"}
        return c, f"至少提到“{'”“'.join(words)}”中的一个"

    if typ == "forbidden":
        words = [topic["bad"]]
        if rng.random() < 0.6:
            words.append(rng.choice(BAD_WORDS))
        c = {"type": "forbidden", "words": words}
        if len(words) == 1:
            return c, f"不要出现“{words[0]}”"
        return c, f"避免出现“{words[0]}”和“{words[1]}”"

    if typ == "format":
        desc, schema = rng.choice(JSON_SCHEMAS)
        return {"type": "format", "format": "json", "schema": schema}, desc

    if typ == "count":
        if rng.random() < 0.65:
            exp = rng.choice([1, 2, 3, 4, 5, 6])
            c = {"type": "count", "unit": "sentence", "expected": exp}
            return c, f"用正好 {exp} 句话完成"
        exp = rng.choice([2, 3, 4, 5])
        c = {"type": "count", "unit": "paragraph", "expected": exp}
        return c, f"正好分成 {exp} 段，段落之间空一行"

    if typ == "paragraphs":
        n = rng.choice([2, 3, 4])
        return {"type": "paragraphs", "n": n}, f"分为 {n} 段，段落之间空一行"

    if typ == "start":
        p = rng.choice(PREFIXES)
        return {"type": "start", "text": p}, f"以“{p}”开头"

    if typ == "end":
        s = rng.choice(SUFFIXES)
        return {"type": "end", "text": s}, f"以“{s}”结尾"

    if typ == "language":
        return {"type": "language", "lang": "zh"}, "用中文解释这个概念，不要整段使用英文"

    if typ == "case":
        mode = rng.choice(["upper", "lower"])
        if mode == "upper":
            return {"type": "case", "mode": "upper"}, "用完整英文句子介绍，且所有英文字母全部大写"
        return {"type": "case", "mode": "lower"}, "用完整英文句子介绍，且所有英文字母全部小写"

    if typ == "punctuation":
        mark = rng.choice(["！", "？"])
        m = rng.choice([2, 3])
        name = "感叹号（！）" if mark == "！" else "问号（？）"
        return {"type": "punctuation", "mark": mark, "min": m}, f"至少在不同位置使用 {m} 个{name}"

    if typ == "nth_paragraph_start":
        ph = rng.choice(PHRASES)
        return {"type": "nth_paragraph_start", "n": 2, "text": ph}, f"第二段以“{ph}”开头"

    if typ == "position":
        word = rng.choice(topic["kw"])
        pos = rng.choice(["first_sentence", "last_sentence"])
        where = "第一句" if pos == "first_sentence" else "最后一句"
        return {"type": "position", "word": word, "position": pos}, f"{where}必须包含“{word}”"

    if typ == "list":
        marker = rng.choice(["ordered", "unordered"])
        mi = rng.choice([3, 4, 5])
        style = "有序列表（如 1. ）" if marker == "ordered" else "无序列表（如 - ）"
        return {"type": "list", "marker": marker, "min_items": mi}, f"用{style}列出至少 {mi} 项"

    if typ == "title":
        return {"type": "title", "prefix": "# "}, "第一行用 Markdown 一级标题（以“# ”开头）"

    if typ == "no_repeat":
        return {"type": "no_repeat", "ngram": 4, "max_repeat": 1}, "文中避免重复使用相同的四字中文短语"

    raise ValueError(typ)


PHRASING_PATTERNS = [
    lambda t, cs: f"请围绕“{t['zh']}”写一段内容，要求：{'；'.join(cs)}。",
    lambda t, cs: f"谈谈你对{t['zh']}的看法，需同时满足以下条件：{'，'.join(cs)}。",
    lambda t, cs: f"关于“{t['zh']}”，请按如下要求作答：{'；'.join(cs)}。",
    lambda t, cs: f"请介绍{t['zh']}，注意{'，并且'.join(cs)}。" if len(cs) == 2 else f"请介绍{t['zh']}，注意：{'；'.join(cs)}。",
    lambda t, cs: f"主题是“{t['zh']}”。请写一篇简短文字，满足：{'，'.join(cs)}。",
]


def build(n: int = 2400, seed: int = 2026, exclude: set[str] | None = None) -> list[dict]:
    exclude = exclude or set()
    rng = random.Random(seed)
    items: list[dict] = []
    seen: set[str] = set()
    tries = 0

    # 对难类略作权重倾斜，提升混合正负对产出
    weights = [
        1.2 if t in ("count", "length", "paragraphs", "nth_paragraph_start", "no_repeat", "position") else 0.9
        for t in TYPES
    ]

    while len(items) < n and tries < n * 40:
        tries += 1
        topic = rng.choice(TRAIN_TOPICS)
        r = rng.random()
        k = 1 if r < 0.40 else (2 if r < 0.85 else 3)

        # 不放回加权抽样 k 个类型
        chosen_types: list[str] = []
        pool = list(zip(TYPES, weights))
        for _ in range(k):
            ts, ws = zip(*pool)
            pick = rng.choices(ts, weights=ws, k=1)[0]
            chosen_types.append(pick)
            pool = [(t, w) for t, w in pool if t != pick]

        if any(t in SOLO_ONLY_TYPES for t in chosen_types):
            chosen_types = [next(t for t in chosen_types if t in SOLO_ONLY_TYPES)]

        constraints: list[dict] = []
        clauses: list[str] = []
        for t in chosen_types:
            c, cl = sample_constraint(t, rng, topic)
            constraints.append(c)
            clauses.append(cl)

        # nth_paragraph_start 自动补 paragraphs(n=3)
        if any(c["type"] == "nth_paragraph_start" for c in constraints):
            if not any(c["type"] == "paragraphs" for c in constraints):
                constraints.append({"type": "paragraphs", "n": 3})
                clauses.append("共分 3 段，段落之间空一行")

        # position 自动补 count(sentence >= 3)
        if any(c["type"] == "position" for c in constraints):
            if not any(c["type"] == "count" for c in constraints):
                exp_s = rng.choice([3, 4])
                constraints.append({"type": "count", "unit": "sentence", "expected": exp_s})
                clauses.append(f"全文正好 {exp_s} 句话")

        if len(constraints) > 3:
            continue
        ok, _ = validate_constraints(constraints, topic=topic)
        if not ok:
            continue

        # 特殊 solo 类型给更自然的题面
        if len(constraints) == 1 and constraints[0]["type"] == "language":
            prompt = f"请用中文解释“{topic['en']}”这个概念，不要整段使用英文。"
        elif len(constraints) == 1 and constraints[0]["type"] == "case":
            prompt = f"围绕“{topic['zh']}”({topic['en']})，{clauses[0]}。"
        else:
            pat = rng.choice(PHRASING_PATTERNS)
            prompt = pat(topic, clauses)

        if prompt in seen or prompt in exclude:
            continue
        seen.add(prompt)
        items.append(
            {
                "id": f"tr2-{len(items) + 1:04d}",
                "topic": topic["zh"],
                "prompt": prompt,
                "constraints": constraints,
            }
        )
    if len(items) < n:
        raise RuntimeError(f"only generated {len(items)} < {n} valid prompts")
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 v2 训练中文约束 prompt")
    ap.add_argument("--out", default="data/generated/prompts_v2_2400.jsonl")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    exclude: set[str] = set()
    for p in (Path("data/zh_test/zh_test.jsonl"), Path("data/zh_test/zh_test_ood.jsonl")):
        if p.exists():
            exclude |= {json.loads(line)["prompt"] for line in p.open(encoding="utf-8") if line.strip()}

    items = build(args.n, args.seed, exclude)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    types = Counter(c["type"] for item in items for c in item["constraints"])
    ks = Counter(len(item["constraints"]) for item in items)
    print(f"wrote {len(items)} prompts to {out}; k_dist={dict(sorted(ks.items()))}")
    print("types:", dict(sorted(types.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
