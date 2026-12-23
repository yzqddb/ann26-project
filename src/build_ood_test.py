#!/usr/bin/env python3
"""生成跨主题/跨参数/跨句式/含未见约束类型的受控 OOD 中文评测集（300 条）。

组成：
- 210 条多约束组合题（140 条 2 约束 + 70 条 3 约束），偏向非天花板类型（count/length/
  paragraphs/nth_paragraph_start/no_repeat/position/punctuation/end/list），
  与训练集（build_prompts_v2.py）和原 zh-test（zh_data.py）在主题、起止短语、
  段落衔接词、JSON Schema 和句式骨架上均严格零重叠；
- 90 条训练未见的 held-out 约束题（no_digits 30 条、separator 30 条、no_english 30 条），
  分别搭配数字敏感主题、分栏主题和科技/数码主题，并部分叠加合法基础约束。

输出：data/zh_test/zh_test_ood.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.build_prompts_v2 import validate_constraints

# 30 个全新 OOD 主题（与 zh_data.py 16 主题、build_prompts_v2.py 48 主题严格零重叠）
OOD_TOPICS: list[dict] = [
    {"zh": "坐高铁", "kw": ["高铁", "准点", "沿途"], "bad": "延误", "tags": ["general", "num"]},
    {"zh": "小菜园", "kw": ["菜园", "邻里", "收获"], "bad": "争执", "tags": ["general"]},
    {"zh": "夜跑", "kw": ["夜跑", "路灯", "呼吸"], "bad": "伤痛", "tags": ["general", "num"]},
    {"zh": "改旧物", "kw": ["改造", "巧思", "环保"], "bad": "丢弃", "tags": ["general"]},
    {"zh": "剪纸", "kw": ["剪纸", "纹样", "传承"], "bad": "机器", "tags": ["general"]},
    {"zh": "逛古镇", "kw": ["古镇", "石板", "静谧"], "bad": "商业", "tags": ["general"]},
    {"zh": "观星", "kw": ["星图", "银河", "望远"], "bad": "光害", "tags": ["general"]},
    {"zh": "做标本", "kw": ["标本", "叶脉", "压制"], "bad": "发霉", "tags": ["general"]},
    {"zh": "自己做饭", "kw": ["厨具", "调味", "省心"], "bad": "外卖", "tags": ["general", "num"]},
    {"zh": "拍胶片", "kw": ["胶卷", "颗粒", "冲洗"], "bad": "修图", "tags": ["general", "tech"]},
    {"zh": "皮划艇", "kw": ["船桨", "水面", "平衡"], "bad": "翻船", "tags": ["general"]},
    {"zh": "看园林", "kw": ["亭台", "借景", "曲径"], "bad": "对称", "tags": ["general"]},
    {"zh": "顺时吃", "kw": ["节气", "时令", "滋补"], "bad": "反季", "tags": ["general"]},
    {"zh": "做木工", "kw": ["刨花", "榫卯", "打磨"], "bad": "铁钉", "tags": ["general"]},
    {"zh": "听广播", "kw": ["广播", "声音", "傍晚"], "bad": "噪音", "tags": ["general"]},
    {"zh": "逛海岛", "kw": ["海岸", "灯塔", "海风"], "bad": "暴雨", "tags": ["general", "num"]},
    {"zh": "爬雪山", "kw": ["海拔", "冰川", "保暖"], "bad": "轻装", "tags": ["general", "num"]},
    {"zh": "写纸信", "kw": ["信纸", "邮戳", "等待"], "bad": "秒回", "tags": ["general"]},
    {"zh": "插花", "kw": ["花枝", "层次", "器皿"], "bad": "杂乱", "tags": ["general"]},
    {"zh": "说方言", "kw": ["乡音", "语调", "代际"], "bad": "消亡", "tags": ["general"]},
    # 数字敏感主题（用于 no_digits）
    {"zh": "旅行预算规划", "kw": ["预算", "住宿", "交通"], "bad": "超支", "tags": ["num"]},
    {"zh": "周末学习日程", "kw": ["作息", "复习", "休息"], "bad": "通宵", "tags": ["num"]},
    {"zh": "厨房配料比例", "kw": ["配比", "盐量", "火候"], "bad": "咸涩", "tags": ["num"]},
    {"zh": "历史朝代更替", "kw": ["朝代", "兴衰", "制度"], "bad": "虚构", "tags": ["num"]},
    {"zh": "健身训练周期", "kw": ["热身", "拉伸", "恢复"], "bad": "拉伤", "tags": ["num"]},
    # 科技/数码易夹英文主题（用于 no_english）
    {"zh": "智能手机续航", "kw": ["电池", "屏幕", "充电"], "bad": "卡顿", "tags": ["tech"]},
    {"zh": "云计算与存储", "kw": ["云端", "备份", "带宽"], "bad": "泄露", "tags": ["tech"]},
    {"zh": "无线网络优化", "kw": ["路由", "信号", "延迟"], "bad": "断连", "tags": ["tech"]},
    {"zh": "芯片制造工艺", "kw": ["晶圆", "光刻", "算力"], "bad": "发热", "tags": ["tech"]},
    {"zh": "开源软件协作", "kw": ["代码", "社区", "维护"], "bad": "封闭", "tags": ["tech"]},
]

# 全新 OOD 短语池（与训练集完全零重叠）
OOD_PREFIXES = [
    "开门见山地说，",
    "若要概括核心，",
    "先摆事实：",
    "结合亲历感受，",
    "从实用角度出发，",
    "不妨先看全局：",
    "谈及这个话题，",
    "简明扼要地讲，",
    "落到实处来看，",
    "先给一个判断：",
]

OOD_SUFFIXES = [
    "言尽于此。",
    "权作抛砖引玉。",
    "大致轮廓如此。",
    "留待日后验证。",
    "愿有所启发。",
    "收束如上。",
    "姑且记下这些。",
    "暂告一段落。",
    "望能提供新视角。",
    "以上为全部要点。",
]

OOD_PHRASES = [
    "转入下一层面，",
    "反观实际操作，",
    "顺着这个思路，",
    "与之形成对照，",
    "往深处探究，",
    "补充一点观察，",
    "放到长远来看，",
    "换到实践场景，",
]

OOD_BAD_WORDS = ["极其", "简直", "当然", "确实", "或者", "只是", "必须", "完全"]

# 多约束组合中偏向非天花板类型
MULTI_TYPES = [
    "count",
    "length",
    "paragraphs",
    "nth_paragraph_start",
    "no_repeat",
    "position",
    "punctuation",
    "end",
    "start",
    "keyword",
    "forbidden",
    "list",
]

MULTI_WEIGHTS = [1.5, 1.4, 1.3, 1.3, 1.3, 1.2, 1.1, 1.0, 0.8, 0.8, 0.8, 0.9]


def _sample_ood_constraint(typ: str, rng: random.Random, topic: dict) -> tuple[dict, str]:
    if typ == "length":
        v = rng.randrange(2)
        if v == 0:
            lo = rng.choice([75, 95, 115])
            hi = lo + rng.choice([25, 35, 45])
            return {"type": "length", "min": lo, "max": hi}, f"全篇非空白字数严格落在 {lo} 至 {hi} 字范围内"
        hi = rng.choice([85, 105, 125])
        return {"type": "length", "max": hi}, f"总字数上限为 {hi} 字（不可超出）"

    if typ == "keyword":
        words = rng.sample(topic["kw"], 2)
        return {"type": "keyword", "words": words, "mode": "all"}, f"行文中务必同时出现“{words[0]}”与“{words[1]}”"

    if typ == "forbidden":
        words = [topic["bad"], rng.choice(OOD_BAD_WORDS)]
        return {"type": "forbidden", "words": words}, f"全程禁用“{words[0]}”和“{words[1]}”二词"

    if typ == "count":
        if rng.random() < 0.7:
            exp = rng.choice([2, 3, 4, 5])
            return {"type": "count", "unit": "sentence", "expected": exp}, f"整段回答恰好包含 {exp} 个句子"
        exp = rng.choice([2, 3, 4])
        return {"type": "count", "unit": "paragraph", "expected": exp}, f"严格组织为 {exp} 个自然段（段间留一空行）"

    if typ == "paragraphs":
        n = rng.choice([2, 3, 4])
        return {"type": "paragraphs", "n": n}, f"拆成 {n} 段书写，相邻段落间以空行隔开"

    if typ == "start":
        p = rng.choice(OOD_PREFIXES)
        return {"type": "start", "text": p}, f"首句必须紧接“{p}”起笔"

    if typ == "end":
        s = rng.choice(OOD_SUFFIXES)
        return {"type": "end", "text": s}, f"末尾须以“{s}”收尾"

    if typ == "punctuation":
        mark = rng.choice(["！", "？"])
        m = rng.choice([2, 3])
        name = "感叹号（！）" if mark == "！" else "问号（？）"
        return {"type": "punctuation", "mark": mark, "min": m}, f"至少在 {m} 处使用{name}"

    if typ == "nth_paragraph_start":
        ph = rng.choice(OOD_PHRASES)
        return {"type": "nth_paragraph_start", "n": 2, "text": ph}, f"第二段开头须为“{ph}”"

    if typ == "position":
        word = rng.choice(topic["kw"])
        pos = rng.choice(["first_sentence", "last_sentence"])
        where = "开篇第一句" if pos == "first_sentence" else "结尾最后一句"
        return {"type": "position", "word": word, "position": pos}, f"{where}中须包含“{word}”"

    if typ == "list":
        marker = rng.choice(["ordered", "unordered"])
        mi = rng.choice([3, 4, 5])
        style = "数字编号列表（如 1. ）" if marker == "ordered" else "短横线无序列表（如 - ）"
        return {"type": "list", "marker": marker, "min_items": mi}, f"以{style}呈现至少 {mi} 条要点"

    if typ == "no_repeat":
        return {"type": "no_repeat", "ngram": 4, "max_repeat": 1}, "全文不得重复出现任意相同的四字汉字片段"

    raise ValueError(typ)


# 与 build_prompts_v2 完全不同的自然任务句式（条件前置 / 场景化 / 角色化）
OOD_TEMPLATES = [
    lambda t, cs: f"假设你在给杂志撰写一篇“{t['zh']}”短评，须严格遵守下列编排要求：{'；'.join(cs)}。",
    lambda t, cs: f"请在满足“{'；'.join(cs)}”的前提下，对“{t['zh']}”做一段简明阐述。",
    lambda t, cs: f"面向初识“{t['zh']}”的读者写一段介绍。格式与写作约束如下：{'；'.join(cs)}。",
    lambda t, cs: f"任务：点评“{t['zh']}”。硬性约束——{'；'.join(cs)}。请直接给出正文。",
]


def build_ood(seed: int = 20261222) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []
    seen: set[str] = set()

    # 1) 210 条多约束组合（140 条 2 约束 + 70 条 3 约束）
    general_topics = [t for t in OOD_TOPICS if "general" in t["tags"]]
    for target_k, count_need in ((2, 140), (3, 70)):
        built = 0
        tries = 0
        while built < count_need and tries < count_need * 80:
            tries += 1
            topic = rng.choice(general_topics)
            chosen: list[str] = []
            pool = list(zip(MULTI_TYPES, MULTI_WEIGHTS))
            for _ in range(target_k):
                ts, ws = zip(*pool)
                pick = rng.choices(ts, weights=ws, k=1)[0]
                chosen.append(pick)
                pool = [(t, w) for t, w in pool if t != pick]

            constraints: list[dict] = []
            clauses: list[str] = []
            for t in chosen:
                c, cl = _sample_ood_constraint(t, rng, topic)
                constraints.append(c)
                clauses.append(cl)

            # nth_paragraph_start 自动补 paragraphs(n=3) 若尚未超 target_k
            if any(c["type"] == "nth_paragraph_start" for c in constraints) and not any(
                c["type"] == "paragraphs" for c in constraints
            ):
                if len(constraints) < 3:
                    constraints.append({"type": "paragraphs", "n": 3})
                    clauses.append("全篇共 3 段且段间空一行")
                else:
                    continue

            if any(c["type"] == "position" for c in constraints) and not any(
                c["type"] == "count" for c in constraints
            ):
                if len(constraints) < 3:
                    exp_s = rng.choice([3, 4])
                    constraints.append({"type": "count", "unit": "sentence", "expected": exp_s})
                    clauses.append(f"全文恰好写 {exp_s} 句话")
                else:
                    continue

            ok, _ = validate_constraints(constraints, topic=topic)
            if not ok:
                continue

            prompt = rng.choice(OOD_TEMPLATES)(topic, clauses)
            if prompt in seen:
                continue
            seen.add(prompt)
            items.append(
                {
                    "id": f"ood-{len(items) + 1:04d}",
                    "split": f"multi_{len(constraints)}c",
                    "topic": topic["zh"],
                    "prompt": prompt,
                    "constraints": constraints,
                }
            )
            built += 1
        if built < count_need:
            raise RuntimeError(f"only built {built} < {count_need} for k={target_k}")

    # 2) 90 条未见 held-out 约束（每类 30 条，均叠加 1 个合法基础约束以防基座饱和）
    num_topics = [t for t in OOD_TOPICS if "num" in t["tags"]]
    tech_topics = [t for t in OOD_TOPICS if "tech" in t["tags"]]

    def add_heldout(held_type: str, topic_pool: list[dict], need: int = 30) -> None:
        built = 0
        tries = 0
        while built < need and tries < need * 50:
            tries += 1
            topic = rng.choice(topic_pool)
            if held_type == "no_digits":
                hc = {"type": "no_digits"}
                hcl = "全文禁止出现任何阿拉伯数字（0-9），涉及数量或时间请一律用汉字表达"
                aux_type = rng.choice(["count", "length", "paragraphs", "end"])
            elif held_type == "separator":
                nsec = rng.choice([3, 4])
                hc = {"type": "separator", "sep": "---", "n": nsec}
                hcl = f"将回答分成 {nsec} 个部分，每两部分之间用单独一行的 --- 分隔"
                aux_type = rng.choice(["length", "start", "end", "forbidden", "keyword"])
            elif held_type == "no_english":
                hc = {"type": "no_english"}
                hcl = "全文使用纯中文表达，不得夹杂任何英文字母（遇到英文缩写请译为中文）"
                aux_type = rng.choice(["count", "length", "paragraphs", "keyword"])
            else:
                raise ValueError(held_type)

            ac, acl = _sample_ood_constraint(aux_type, rng, topic)
            constraints = [hc, ac]
            ok, _ = validate_constraints(constraints, topic=topic)
            if not ok:
                continue

            prompt = rng.choice(OOD_TEMPLATES)(topic, [hcl, acl])
            if prompt in seen:
                continue
            seen.add(prompt)
            items.append(
                {
                    "id": f"ood-{len(items) + 1:04d}",
                    "split": f"heldout_{held_type}",
                    "topic": topic["zh"],
                    "prompt": prompt,
                    "constraints": constraints,
                }
            )
            built += 1
        if built < need:
            raise RuntimeError(f"only built {built} < {need} for heldout {held_type}")

    add_heldout("no_digits", num_topics, 30)
    add_heldout("separator", general_topics, 30)
    add_heldout("no_english", tech_topics, 30)

    rng.shuffle(items)
    for idx, item in enumerate(items, 1):
        item["id"] = f"ood-{idx:04d}"
    return items


def check_ngram_overlap(train_prompts: list[str], test_prompts: list[str], n: int = 13) -> float:
    train_grams: set[str] = set()
    for p in train_prompts:
        if len(p) >= n:
            for i in range(len(p) - n + 1):
                train_grams.add(p[i : i + n])
    if not test_prompts:
        return 0.0
    hit = 0
    for p in test_prompts:
        if len(p) >= n and any(p[i : i + n] in train_grams for i in range(len(p) - n + 1)):
            hit += 1
    return hit / len(test_prompts)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 zh-test-ood 评测集")
    ap.add_argument("--out", default="data/zh_test/zh_test_ood.jsonl")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    items = build_ood(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    splits = Counter(i["split"] for i in items)
    types = Counter(c["type"] for i in items for c in i["constraints"])
    print(f"wrote {len(items)} OOD items to {out}")
    print("splits:", dict(sorted(splits.items())))
    print("types:", dict(sorted(types.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
