import unittest

from src.checker import check_constraint, check_item, evaluate


def c(type_, **kw):
    return {"type": type_, **kw}


class CheckerTest(unittest.TestCase):
    def check(self, text, constraint):
        r = check_constraint(text, constraint)
        return r["strict"], r["loose"], r["detail"]

    def test_length(self):
        strict, loose, _ = self.check("春天来了，河流解冻。", c("length", min=8, max=12))
        self.assertTrue(strict)
        strict, loose, _ = self.check("春天来了，河流解冻。", c("length", min=11, max=12))
        self.assertFalse(strict)
        self.assertTrue(loose)

    def test_keyword(self):
        self.assertTrue(self.check("春天来了", c("keyword", words=["春天"]))[0])
        self.assertFalse(self.check("春天来了", c("keyword", words=["春天", "河流"]))[0])
        # 宽松模式忽略空白与标点
        self.assertFalse(self.check("春 天，来 了", c("keyword", words=["春天"]))[0])
        self.assertTrue(self.check("春 天，来 了", c("keyword", words=["春天"]))[1])

    def test_forbidden(self):
        self.assertFalse(self.check("但是春天来了", c("forbidden", words=["但是"]))[0])
        self.assertTrue(self.check("春天来了", c("forbidden", words=["但是"]))[0])

    def test_format(self):
        good = '{"name": "小明", "age": 12}'
        schema = {
            "type": "object",
            "required": ["name", "age"],
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        }
        self.assertTrue(self.check(good, c("format", format="json", schema=schema))[0])
        noisy = '答案是：{"name":"小明","age":12} 谢谢'
        self.assertFalse(self.check(noisy, c("format", format="json", schema=schema))[0])
        self.assertTrue(self.check(noisy, c("format", format="json", schema=schema))[1])

    def test_count(self):
        text = "第一句。第二句！第三句？"
        self.assertTrue(self.check(text, c("count", unit="sentence", expected=3))[0])
        self.assertFalse(self.check(text, c("count", unit="sentence", expected=4))[0])

    def test_paragraphs(self):
        text = "第一段。\n\n第二段。\n\n第三段。"
        self.assertTrue(self.check(text, c("paragraphs", n=3))[0])
        self.assertFalse(self.check(text, c("paragraphs", n=2))[0])

    def test_start_end(self):
        self.assertTrue(self.check("报告：春天来了", c("start", text="报告："))[0])
        self.assertTrue(self.check("春天来了。谢谢", c("end", text="谢谢"))[0])
        self.assertFalse(self.check("春天来了。谢谢！", c("end", text="谢谢"))[0])

    def test_language(self):
        self.assertFalse(self.check("你好世界hello", c("language", lang="zh"))[0])
        self.assertTrue(self.check("你好世界hello", c("language", lang="zh"))[1])
        self.assertTrue(self.check("你好，世界。", c("language", lang="zh"))[0])

    def test_case(self):
        self.assertTrue(self.check("HELLO WORLD 123", c("case", mode="upper"))[0])
        self.assertFalse(self.check("Hello WORLD", c("case", mode="upper"))[0])
        self.assertTrue(self.check("HELLO WORLd", c("case", mode="upper"))[1])

    def test_punctuation(self):
        self.assertTrue(self.check("好！很好！真好！", c("punctuation", mark="！", min=3))[0])

    def test_nth_paragraph_start(self):
        text = "开头。\n\n第二段以这里开始。"
        self.assertTrue(self.check(text, c("nth_paragraph_start", n=2, text="第二段"))[0])
        self.assertFalse(self.check(text, c("nth_paragraph_start", n=1, text="第二段"))[0])

    def test_position(self):
        text = "首先说春天。然后说别的。"
        self.assertTrue(self.check(text, c("position", word="春天", position="first_sentence"))[0])
        self.assertFalse(self.check(text, c("position", word="春天", position="last_sentence"))[0])

    def test_list(self):
        self.assertTrue(self.check("1. 苹果\n2. 香蕉\n3. 橘子", c("list", marker="ordered", min_items=3))[0])
        self.assertFalse(self.check("1. 苹果\n2. 香蕉", c("list", marker="ordered", min_items=3))[0])

    def test_title(self):
        self.assertTrue(self.check("# 春天\n正文", c("title", prefix="# "))[0])
        self.assertFalse(self.check("春天\n正文", c("title", prefix="# "))[0])

    def test_no_repeat(self):
        self.assertFalse(self.check("春天来了春天来了", c("no_repeat", ngram=4, max_repeat=1))[0])
        self.assertTrue(self.check("春天来了，河流解冻。", c("no_repeat", ngram=4, max_repeat=1))[0])

    def test_item_all_constraints(self):
        item = {
            "id": "t1",
            "response": "# 春天\n\n春天来了。\n\n春天真好。",
            "constraints": [
                c("title", prefix="# "),
                c("keyword", words=["春天"]),
                c("paragraphs", n=3),
                c("forbidden", words=["冬天"]),
            ],
        }
        out = check_item(item)
        self.assertTrue(out["strict"], out)
        self.assertTrue(out["loose"])

    def test_evaluate(self):
        rows = [
            {"id": "a", "response": "春天来了。", "constraints": [c("keyword", words=["春天"])]},
            {"id": "b", "response": "冬天来了。", "constraints": [c("keyword", words=["春天"])]},
        ]
        out, report = evaluate(rows)
        self.assertEqual(report["n"], 2)
        self.assertAlmostEqual(report["strict_acc"], 0.5)
        self.assertEqual(out[0]["id"], "a")


if __name__ == "__main__":
    unittest.main()
