import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from src.build_ood_test import OOD_PHRASES, OOD_PREFIXES, OOD_SUFFIXES, OOD_TOPICS, build_ood, check_ngram_overlap
from src.build_prompts_v2 import PHRASES, PREFIXES, SUFFIXES, TRAIN_TOPICS, build, validate_constraints
from src.checker import check_constraint, check_item, count_sentences, split_sentences_v2
from src.filter import filter_candidates
from src.generate import check_diversity_gate, load_resume_state
from src.io_utils import read_jsonl, write_json, write_jsonl
from src.train_utils import filter_dataclass_kwargs, find_latest_checkpoint
from src.zh_data import TOPICS as V1_TOPICS


class V2CheckerTests(unittest.TestCase):
    def test_quote_aware_sentence_splitting(self):
        self.assertEqual(len(split_sentences_v2("“春天来了。”")), 1)
        self.assertEqual(count_sentences("“春天来了。”", version="v2"), 1)
        r = check_constraint("“春天来了。”", {"type": "position", "word": "春天", "position": "last_sentence"}, version="v2")
        self.assertTrue(r["strict"], r)

    def test_count_paragraph_loose_and_floor(self):
        # 单换行分 4 段：strict fail, v2 loose pass
        text = "第一段内容较长。\n第二段内容较长。\n第三段内容较长。\n第四段内容较长。"
        r = check_constraint(text, {"type": "count", "unit": "paragraph", "expected": 4}, version="v2")
        self.assertFalse(r["strict"])
        self.assertTrue(r["loose"])
        # expected=1 时空输出不得通过 loose
        r0 = check_constraint("", {"type": "count", "unit": "sentence", "expected": 1}, version="v2")
        self.assertFalse(r0["strict"])
        self.assertFalse(r0["loose"])

    def test_case_min_letters_v2(self):
        r = check_constraint("春天真美 A", {"type": "case", "mode": "upper"}, version="v2")
        self.assertFalse(r["strict"])
        self.assertFalse(r["loose"])
        r2 = check_constraint("SPRING IS HERE TODAY.", {"type": "case", "mode": "upper"}, version="v2")
        self.assertTrue(r2["strict"])

    def test_no_repeat_v2_short_and_cross_sentence(self):
        # 短文本/空文本不得白嫖通过
        self.assertFalse(check_constraint("", {"type": "no_repeat"}, version="v2")["strict"])
        self.assertFalse(check_constraint("春天来了。", {"type": "no_repeat"}, version="v2")["strict"])
        # 跨句拼接不应被算作重复 4-gram
        text = "我们热爱清晨微风，今天看到美丽山水。今天看到新的希望，大家一起努力生活下去吧，真是令人愉悦的一天。"
        # "今天看到" 在同一句内出现 2 次 -> strict fail
        self.assertFalse(check_constraint(text, {"type": "no_repeat"}, version="v2")["strict"])
        # 跨标点拼接 "山水今天" 不应误杀
        text2 = "清晨微风拂过山水。今天阳光格外明媚，大家在草坪上安静地阅读着喜爱的文学作品。"
        self.assertTrue(check_constraint(text2, {"type": "no_repeat"}, version="v2")["strict"])

    def test_list_v2_chinese_dunhao_and_no_dup(self):
        self.assertTrue(
            check_constraint("1、苹果很好吃\n2、香蕉很香甜\n3、橘子很多汁", {"type": "list", "marker": "ordered", "min_items": 3}, version="v2")["strict"]
        )
        # 重复编号必须 strict fail
        self.assertFalse(
            check_constraint("1. 苹果很好吃\n1. 香蕉很香甜\n1. 橘子很多汁", {"type": "list", "marker": "ordered", "min_items": 3}, version="v2")["strict"]
        )

    def test_format_v2_fence_and_empty_string(self):
        schema = {
            "type": "object",
            "required": ["名称", "等级"],
            "properties": {"名称": {"type": "string"}, "等级": {"type": "string"}},
        }
        c = {"type": "format", "format": "json", "schema": schema}
        # 单字合法值 "优" 应通过
        r_ok = check_item({"id": "1", "response": '{"名称": "茶叶", "等级": "优"}', "constraints": [c]}, version="v2")
        self.assertTrue(r_ok["strict"])
        # 空字符串必须失败
        r_empty = check_item({"id": "2", "response": '{"名称": "", "等级": "优"}', "constraints": [c]}, version="v2")
        self.assertFalse(r_empty["strict"])
        # Markdown 代码围栏在 v2 strict 失败、loose 通过
        r_fence = check_item({"id": "3", "response": '```json\n{"名称": "茶叶", "等级": "优"}\n```', "constraints": [c]}, version="v2")
        self.assertFalse(r_fence["strict"])
        self.assertTrue(r_fence["loose"])

    def test_punctuation_v2_collapse_consecutive(self):
        r = check_constraint("真是太棒了！！！", {"type": "punctuation", "mark": "！", "min": 3}, version="v2")
        self.assertFalse(r["strict"])
        r2 = check_constraint("第一句太棒了！第二句真不错！第三句很精彩！", {"type": "punctuation", "mark": "！", "min": 3}, version="v2")
        self.assertTrue(r2["strict"])

    def test_heldout_verifiers(self):
        self.assertTrue(check_constraint("预算分成住宿、饮食和交通三部分。", {"type": "no_digits"}, version="v2")["strict"])
        self.assertFalse(check_constraint("预算大概 3000 元。", {"type": "no_digits"}, version="v2")["strict"])
        self.assertTrue(check_constraint("第一部分内容\n---\n第二部分内容\n---\n第三部分内容", {"type": "separator", "sep": "---", "n": 3}, version="v2")["strict"])
        self.assertFalse(check_constraint("第一部分内容\n---\n第二部分内容", {"type": "separator", "sep": "---", "n": 3}, version="v2")["strict"])
        self.assertTrue(check_constraint("无线网络优化需要合理摆放路由器位置。", {"type": "no_english"}, version="v2")["strict"])
        self.assertFalse(check_constraint("优化 Wi-Fi 信号可以提升网速。", {"type": "no_english"}, version="v2")["strict"])

    def test_min_content_hygiene_v2(self):
        r = check_item({"id": "h1", "response": "谢谢。", "constraints": [{"type": "end", "text": "谢谢。"}]}, version="v2")
        self.assertFalse(r["strict"])


class ConflictAndOODTests(unittest.TestCase):
    def test_conflict_matrix(self):
        bad_cases = [
            [{"type": "start", "text": "首先，"}, {"type": "title", "prefix": "# "}],
            [{"type": "paragraphs", "n": 2}, {"type": "count", "unit": "paragraph", "expected": 3}],
            [{"type": "punctuation", "mark": "！", "min": 3}, {"type": "count", "unit": "sentence", "expected": 2}],
            [{"type": "end", "text": "谢谢。"}, {"type": "position", "word": "春天", "position": "last_sentence"}],
            [{"type": "list", "marker": "ordered", "min_items": 3}, {"type": "no_digits"}],
            [{"type": "separator", "sep": "---", "n": 3}, {"type": "paragraphs", "n": 3}],
            [{"type": "keyword", "words": ["咖啡", "水温"], "mode": "all"}, {"type": "forbidden", "words": ["咖啡"]}],
        ]
        for cs in bad_cases:
            ok, _ = validate_constraints(cs)
            self.assertFalse(ok, f"should reject conflicting constraints: {cs}")

    def test_disjoint_pools_and_zero_ngram_overlap(self):
        train_t = {t["zh"] for t in TRAIN_TOPICS}
        ood_t = {t["zh"] for t in OOD_TOPICS}
        v1_t = {t["zh"] for t in V1_TOPICS}
        self.assertEqual(train_t & ood_t, set())
        self.assertEqual(v1_t & ood_t, set())
        self.assertEqual(set(PREFIXES) & set(OOD_PREFIXES), set())
        self.assertEqual(set(SUFFIXES) & set(OOD_SUFFIXES), set())
        self.assertEqual(set(PHRASES) & set(OOD_PHRASES), set())

        train_items = build(n=600, seed=2026)
        ood_items = build_ood(seed=20261222)
        self.assertEqual(len(ood_items), 300)
        overlap = check_ngram_overlap([x["prompt"] for x in train_items], [x["prompt"] for x in ood_items], n=13)
        self.assertEqual(overlap, 0.0, f"non-zero 13-gram overlap: {overlap}")

    def test_filter_decoupling_and_dpo_parity(self):
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "cand.jsonl"
            rows = []
            # 10 个 prompt：前 4 个全过，中间 4 个混合（sample 0 fail, sample 1 pass），后 2 个全挂
            for i in range(10):
                cs = [{"type": "keyword", "words": ["春天"], "mode": "all"}]
                prompt = f"围绕春天写一段话，必须包含春天。({i})"
                if i < 4:
                    resps = ["春天来了，微风吹拂着温暖的草地和花朵。", "春天到了，到处都是生机勃勃的绿色景色。"]
                elif i < 8:
                    resps = ["冬天过去之后，微风吹拂着温暖的草地和花朵。", "春天到了，微风吹拂着温暖的草地和花朵。"]
                else:
                    resps = ["冬天来了，寒风吹拂着寂静的街道和屋顶。", "冬天到了，雪花落满了寂静的街道和屋顶。"]
                for k, resp in enumerate(resps):
                    rows.append({"id": f"p-{i}", "prompt": prompt, "constraints": cs, "response": resp, "sample_idx": k})
            inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

            sft_p, raw_p, hard_p, dpo_p, rep_p = [Path(td) / name for name in ("sft.jsonl", "raw.jsonl", "hard.jsonl", "dpo.jsonl", "rep.json")]
            subprocess.run(
                [
                    sys.executable, "-m", "src.filter",
                    "--input", str(inp),
                    "--sft-out", str(sft_p),
                    "--raw-out", str(raw_p),
                    "--hard-sft-out", str(hard_p),
                    "--dpo-out", str(dpo_p),
                    "--report", str(rep_p),
                    "--version", "v2",
                    "--n", "8",
                    "--seed", "42",
                ],
                check=True,
                capture_output=True,
            )
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            self.assertEqual(rep["sft_n"], 8)
            self.assertEqual(rep["raw_n"], 8)
            self.assertEqual(rep["prompts_no_strict"], 2)
            # raw 无条件抽样，必然包含失败样本，strict_acc 显著低于 1.0
            self.assertLess(rep["raw_strict_acc"], 1.0)
            # DPO 与 hard_sft 严格 1:1 对齐（4 个混合题）
            self.assertEqual(rep["mixed_dpo_pairs"], 4)
            self.assertEqual(rep["hard_sft_n"], 4)


class HelperUtilsTests(unittest.TestCase):
    def test_io_utils_roundtrip_and_limit(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sub" / "rows.jsonl"
            data = [{"id": 1, "text": "中文"}, {"id": 2, "text": "测试"}, {"id": 3, "text": "样例"}]
            write_jsonl(p, data)
            self.assertEqual(read_jsonl(p), data)
            self.assertEqual(read_jsonl(p, limit=2), data[:2])
            jp = Path(td) / "sub" / "obj.json"
            write_json(jp, {"ok": True, "n": 3})
            self.assertEqual(json.loads(jp.read_text(encoding="utf-8")), {"ok": True, "n": 3})

    def test_train_utils_checkpoint_and_dataclass_filter(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(find_latest_checkpoint(Path(td) / "missing"))
            self.assertIsNone(find_latest_checkpoint(td))
            for name in ("checkpoint-50", "checkpoint-150", "checkpoint-100", "checkpoint-bad"):
                (Path(td) / name).mkdir()
            self.assertEqual(Path(find_latest_checkpoint(td)).name, "checkpoint-150")

        @dataclass
        class DummyCfg:
            lr: float = 1e-4
            bf16: bool = True

        filtered = filter_dataclass_kwargs(DummyCfg, {"lr": 5e-5, "bf16": False, "unknown_field": 123})
        self.assertEqual(filtered, {"lr": 5e-5, "bf16": False})

    def test_generate_resume_and_diversity_gate(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.jsonl"
            write_jsonl(
                p,
                [
                    {"id": "a", "sample_idx": 0, "response": "回答一"},
                    {"id": "a", "sample_idx": 1, "response": "回答二"},
                    {"id": "b", "sample_idx": 0, "response": "重复"},
                    {"id": "b", "sample_idx": 1, "response": "重复"},
                ],
            )
            done, by_id = load_resume_state(p)
            self.assertEqual(done, {("a", 0), ("a", 1), ("b", 0), ("b", 1)})
            ident, rate, mean_u = check_diversity_gate(["a", "b"], by_id, n=2, max_identical_rate=0.5)
            self.assertEqual(ident, 1)
            self.assertAlmostEqual(rate, 0.5)
            self.assertAlmostEqual(mean_u, 1.5)
            with self.assertRaises(RuntimeError):
                check_diversity_gate(["a", "b"], by_id, n=2, max_identical_rate=0.25)

    def test_filter_candidates_direct_api(self):
        cs = [{"type": "end", "text": "以上。"}]
        groups = {
            "p1": [
                {"id": "p1", "prompt": "题1", "constraints": cs, "response": "这是一段足够长的通过回答内容。以上。", "sample_idx": 0},
                {"id": "p1", "prompt": "题1", "constraints": cs, "response": "这是一段足够长的失败回答内容。", "sample_idx": 1},
            ]
        }
        sft, raw, hard, dpo, rep = filter_candidates(groups, version="v2", n=1, seed=42)
        self.assertEqual((len(sft), len(raw), len(hard), len(dpo)), (1, 1, 1, 1))
        self.assertEqual(rep["mixed_dpo_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
