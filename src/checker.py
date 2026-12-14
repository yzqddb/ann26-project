#!/usr/bin/env python3
"""中文可验证约束检查器 v0。

输入 JSONL，每行形如：
  {"id": "...", "prompt": "...", "response": "...", "constraints": [...]}

输出 JSONL，每行形如：
  {"id": "...", "strict": true, "loose": false,
   "constraints": [{"type": "...", "strict": true, "loose": false, "detail": "..."}],
   "n_constraints": 3}

约束类型见 docs/spec/constraints_v0.md 与 VERIFIERS。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]")
SENT_RE = re.compile(r"[。！？!?；;]+")
NONSPACE_RE = re.compile(r"\s+")
NORM_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)


def strip_fence(text: str) -> str:
    """去掉最外层的一对 Markdown 代码围栏。"""
    t = text.strip()
    m = re.match(r"^```(?:json|JSON)?\s*\n?(.*?)\n?```$", t, re.S)
    return m.group(1).strip() if m else t


def norm(text: str) -> str:
    """去掉空白与标点，英文转小写，用于宽松匹配。"""
    return NORM_RE.sub("", text).lower()


def count_sentences(text: str) -> int:
    return len([s for s in SENT_RE.split(text) if s.strip()])


def strict_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def loose_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]


def _range_ok(n: int, lo: int | None, hi: int | None) -> bool:
    return (lo is None or n >= lo) and (hi is None or n <= hi)


def _slack(lo: int | None, hi: int | None, ratio: float = 0.1) -> int:
    base = hi if hi is not None else (lo or 0)
    return max(1, int(round(base * ratio)))


# ---------------------------------------------------------------- verifiers


def v_length(text: str, c: dict) -> tuple[bool, bool, str]:
    n = len(NONSPACE_RE.sub("", text))
    lo, hi = c.get("min"), c.get("max")
    strict = _range_ok(n, lo, hi)
    s = _slack(lo, hi)
    loose = _range_ok(n, None if lo is None else max(0, lo - s), None if hi is None else hi + s)
    return strict, loose, f"chars={n} range=[{lo},{hi}]"


def v_keyword(text: str, c: dict) -> tuple[bool, bool, str]:
    words = c["words"]
    mode = c.get("mode", "all")
    raw = [w.lower() in text.lower() for w in words]
    normed = [norm(w) in norm(text) for w in words]
    if mode == "any":
        strict = any(raw)
        loose = strict or any(normed)
    else:
        strict = all(raw)
        loose = strict or all(normed)
    return strict, loose, f"keywords={words} mode={mode}"


def v_forbidden(text: str, c: dict) -> tuple[bool, bool, str]:
    words = c["words"]
    hit = [w for w in words if w.lower() in text.lower()]
    return not hit, not hit, f"forbidden_hit={hit}"


def _schema_errors(obj: Any, schema: dict, path: str = "$") -> list[str]:
    """最小 JSON Schema 子集：type/properties/required/items/enum/const/范围。"""
    errs: list[str] = []
    if "const" in schema and obj != schema["const"]:
        errs.append(f"{path}: expected const {schema['const']!r}")
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: not in enum {schema['enum']!r}")
    typ = schema.get("type")
    if typ is None:
        return errs
    ok = True
    if typ == "object":
        ok = isinstance(obj, dict)
        if ok:
            for key in schema.get("required", []):
                if key not in obj:
                    errs.append(f"{path}: missing required {key!r}")
            for key, sub in schema.get("properties", {}).items():
                if key in obj:
                    errs.extend(_schema_errors(obj[key], sub, f"{path}.{key}"))
    elif typ == "array":
        ok = isinstance(obj, list)
        if ok:
            if "minItems" in schema and len(obj) < schema["minItems"]:
                errs.append(f"{path}: fewer than {schema['minItems']} items")
            if "maxItems" in schema and len(obj) > schema["maxItems"]:
                errs.append(f"{path}: more than {schema['maxItems']} items")
            if isinstance(schema.get("items"), dict):
                for i, item in enumerate(obj):
                    errs.extend(_schema_errors(item, schema["items"], f"{path}[{i}]"))
    elif typ == "string":
        ok = isinstance(obj, str)
    elif typ == "integer":
        ok = isinstance(obj, int) and not isinstance(obj, bool)
    elif typ == "number":
        ok = isinstance(obj, (int, float)) and not isinstance(obj, bool)
    elif typ == "boolean":
        ok = isinstance(obj, bool)
    elif typ == "null":
        ok = obj is None
    else:
        errs.append(f"{path}: unsupported schema type {typ!r}")
    if not ok:
        errs.append(f"{path}: expected {typ}, got {type(obj).__name__}")
    if ok and typ in ("integer", "number"):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: above maximum {schema['maximum']}")
    return errs


def v_format(text: str, c: dict) -> tuple[bool, bool, str]:
    fmt = c.get("format", "json")
    if fmt != "json":
        return False, False, f"unsupported format={fmt}"
    body = strip_fence(text)
    obj, strict_err = None, None
    try:
        obj = json.loads(body)
    except Exception as exc:  # noqa: BLE001
        strict_err = str(exc)
    if obj is not None:
        errs = _schema_errors(obj, c.get("schema", {}))
        return not errs, not errs, "; ".join(errs) or "json ok"
    # loose：从文本中截取第一个 { 到最后一个 } 再解析
    i, j = body.find("{"), body.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(body[i : j + 1])
            errs = _schema_errors(obj, c.get("schema", {}))
            return False, not errs, "; ".join(errs) or "json recovered"
        except Exception:  # noqa: BLE001
            pass
    return False, False, f"json parse error: {strict_err}"


def v_count(text: str, c: dict) -> tuple[bool, bool, str]:
    unit = c.get("unit", "sentence")
    if unit == "sentence":
        n = count_sentences(text)
    elif unit == "paragraph":
        n = len(strict_paragraphs(text))
    elif unit == "char":
        n = len(NONSPACE_RE.sub("", text))
    else:
        return False, False, f"unsupported unit={unit}"
    exp, lo, hi = c.get("expected"), c.get("min"), c.get("max")
    if exp is not None:
        lo = hi = exp
    strict = _range_ok(n, lo, hi)
    s = _slack(lo, hi)
    loose = _range_ok(n, None if lo is None else max(0, lo - s), None if hi is None else hi + s)
    return strict, loose, f"{unit}={n} range=[{lo},{hi}]"


def v_paragraphs(text: str, c: dict) -> tuple[bool, bool, str]:
    n = c.get("n", c.get("expected"))
    strict = len(strict_paragraphs(text)) == n
    loose = len(loose_paragraphs(text)) == n or abs(len(loose_paragraphs(text)) - n) <= 1
    return strict, loose, f"paragraphs={len(strict_paragraphs(text))} expected={n}"


def v_start(text: str, c: dict) -> tuple[bool, bool, str]:
    target = c["text"]
    t = text.lstrip()
    strict = t.startswith(target)
    loose = strict or norm(t).startswith(norm(target))
    return strict, loose, f"start={target!r}"


def v_end(text: str, c: dict) -> tuple[bool, bool, str]:
    target = c["text"]
    t = text.rstrip()
    strict = t.endswith(target)
    loose = strict or norm(t).endswith(norm(target))
    return strict, loose, f"end={target!r}"


def v_language(text: str, c: dict) -> tuple[bool, bool, str]:
    lang = c.get("lang", "zh")
    if lang != "zh":
        return False, False, f"unsupported lang={lang}"
    chars = [ch for ch in text if not ch.isspace()]
    ratio = sum(1 for ch in chars if CJK_RE.match(ch)) / max(1, len(chars))
    strict = ratio >= c.get("min_ratio", 0.5)
    loose = ratio >= c.get("loose_ratio", 0.3)
    return strict, loose, f"cjk_ratio={ratio:.2f}"


def v_case(text: str, c: dict) -> tuple[bool, bool, str]:
    mode = c.get("mode", "upper")
    letters = LATIN_RE.findall(text)
    if not letters:
        return False, False, "no latin letters"
    if mode == "upper":
        good = sum(1 for ch in letters if ch.isupper())
    elif mode == "lower":
        good = sum(1 for ch in letters if ch.islower())
    else:
        return False, False, f"unsupported mode={mode}"
    strict = good == len(letters)
    loose = good / len(letters) >= c.get("loose_ratio", 0.8)
    return strict, loose, f"latin={len(letters)} {mode}={good}"


def v_punctuation(text: str, c: dict) -> tuple[bool, bool, str]:
    mark = c["mark"]
    n = text.count(mark)
    lo, hi = c.get("min"), c.get("max")
    strict = _range_ok(n, lo, hi)
    s = _slack(lo, hi)
    loose = _range_ok(n, None if lo is None else max(0, lo - s), None if hi is None else hi + s)
    return strict, loose, f"mark={mark!r} count={n} range=[{lo},{hi}]"


def _paragraph_at(text: str, n: int, loose: bool) -> str | None:
    ps = loose_paragraphs(text) if loose else strict_paragraphs(text)
    if n == 0:
        return ps[0] if ps else None
    if n < 0:
        return ps[n] if len(ps) >= abs(n) else None
    return ps[n - 1] if len(ps) >= n else None


def v_nth_paragraph_start(text: str, c: dict) -> tuple[bool, bool, str]:
    n = int(c.get("n", 2))
    target = c["text"]
    p = _paragraph_at(text, n, loose=False)
    strict = p is not None and p.lstrip().startswith(target)
    lp = _paragraph_at(text, n, loose=True)
    loose = strict or (lp is not None and norm(lp).startswith(norm(target)))
    return strict, loose, f"paragraph={n} start={target!r}"


def v_position(text: str, c: dict) -> tuple[bool, bool, str]:
    word = c["word"]
    pos = c.get("position", "first_sentence")
    sents = [s.strip() for s in re.split(r"[。！？!?]+", text) if s.strip()]
    if not sents:
        return False, False, "no sentence"
    if pos == "first_sentence":
        strict = word in sents[0]
        loose = strict or word in "".join(sents[:2])
    elif pos == "last_sentence":
        strict = word in sents[-1]
        loose = strict or word in "".join(sents[-2:])
    else:
        return False, False, f"unsupported position={pos}"
    return strict, loose, f"word={word!r} position={pos}"


def v_list(text: str, c: dict) -> tuple[bool, bool, str]:
    marker = c.get("marker", "ordered")
    if marker == "ordered":
        pat = re.compile(r"^\s*\d+[.、)]\s+")
    elif marker == "unordered":
        pat = re.compile(r"^\s*[-*+•]\s+")
    else:
        return False, False, f"unsupported marker={marker}"
    n = sum(1 for line in text.splitlines() if pat.match(line))
    need = int(c.get("min_items", c.get("n", 1)))
    strict = n >= need
    loose = n >= max(0, need - 1)
    return strict, loose, f"list_items={n} min={need} marker={marker}"


def v_title(text: str, c: dict) -> tuple[bool, bool, str]:
    prefix = c.get("prefix", "# ")
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    strict = first.startswith(prefix)
    loose = bool(re.match(r"^#{1,6}\s*\S", first))
    return strict, loose, f"first_line={first[:30]!r}"


def v_no_repeat(text: str, c: dict) -> tuple[bool, bool, str]:
    n = int(c.get("ngram", 4))
    max_repeat = int(c.get("max_repeat", 1))
    seq = [ch for ch in text if CJK_RE.match(ch)]
    if len(seq) < n + 1:
        return True, True, "text too short"
    counts = Counter("".join(seq[i : i + n]) for i in range(len(seq) - n + 1))
    strict = max(counts.values(), default=0) <= max_repeat
    if n + 1 <= len(seq):
        counts2 = Counter("".join(seq[i : i + n + 1]) for i in range(len(seq) - n))
        loose = max(counts2.values(), default=0) <= max_repeat
    else:
        loose = strict
    top = counts.most_common(1)[0] if counts else ("", 0)
    return strict, loose, f"ngram={n} max_count={top[1]} top={top[0]!r}"


VERIFIERS = {
    "length": v_length,
    "keyword": v_keyword,
    "forbidden": v_forbidden,
    "format": v_format,
    "count": v_count,
    "paragraphs": v_paragraphs,
    "start": v_start,
    "end": v_end,
    "language": v_language,
    "case": v_case,
    "punctuation": v_punctuation,
    "nth_paragraph_start": v_nth_paragraph_start,
    "position": v_position,
    "list": v_list,
    "title": v_title,
    "no_repeat": v_no_repeat,
}


def check_constraint(text: str, c: dict) -> dict:
    typ = c.get("type")
    fn = VERIFIERS.get(typ)
    if fn is None:
        return {"type": typ, "strict": False, "loose": False, "detail": f"unknown type {typ!r}"}
    try:
        strict, loose, detail = fn(text, c)
    except Exception as exc:  # noqa: BLE001
        return {"type": typ, "strict": False, "loose": False, "detail": f"error: {exc}"}
    return {"type": typ, "strict": strict, "loose": loose, "detail": detail}


def check_item(item: dict) -> dict:
    response = item.get("response", "") or ""
    text = strip_fence(response)
    results = [check_constraint(text, c) for c in item.get("constraints", [])]
    return {
        "id": item.get("id"),
        "strict": all(r["strict"] for r in results) if results else False,
        "loose": all(r["loose"] for r in results) if results else False,
        "constraints": results,
        "n_constraints": len(results),
    }


def evaluate(rows: list[dict]) -> tuple[list[dict], dict]:
    out = [check_item(row) for row in rows]
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "strict": 0, "loose": 0})
    for row in out:
        for r in row["constraints"]:
            b = by_type[r["type"]]
            b["n"] += 1
            b["strict"] += int(r["strict"])
            b["loose"] += int(r["loose"])
    n = len(out)
    report = {
        "n": n,
        "strict_acc": sum(r["strict"] for r in out) / n if n else 0.0,
        "loose_acc": sum(r["loose"] for r in out) / n if n else 0.0,
        "by_type": {
            k: {
                "n": v["n"],
                "strict_acc": v["strict"] / v["n"] if v["n"] else 0.0,
                "loose_acc": v["loose"] / v["n"] if v["n"] else 0.0,
            }
            for k, v in sorted(by_type.items())
        },
    }
    return out, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="中文可验证约束检查器")
    ap.add_argument("--input", required=True, help="输入 JSONL")
    ap.add_argument("--output", help="逐条判定 JSONL")
    ap.add_argument("--report", help="汇总指标 JSON")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    rows = []
    with Path(args.input).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break
    out, report = evaluate(rows)
    if args.output:
        with Path(args.output).open("w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.report:
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
