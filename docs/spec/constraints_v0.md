# 中文可验证约束规范 v0

> 状态：v0（2026-12-14）。实现：`src/checker.py`；测试：`tests/test_checker.py`；测试集：`data/zh_test/zh_test.jsonl`。

## 1. 数据格式

每条样本一行 JSON：

```json
{
  "id": "zh-0001",
  "prompt": "请写一段介绍“春天”的文字，字数在 80 到 120 字之间。",
  "response": "……",
  "constraints": [
    {"type": "length", "min": 80, "max": 120}
  ]
}
```

- `prompt`：给模型的自然语言指令，约束以自然语言写入。
- `response`：模型输出；离线评测时由 `src/generate.py` 填充。
- `constraints`：程序可验证的约束列表；一条样本 1–3 个。
- `strict`：所有约束严格通过；`loose`：所有约束宽松通过。指标沿用 IFEval 的 prompt/inst × strict/loose 四指标。

## 2. 约束类型

| type | 参数 | 严格判定 | 宽松判定 |
|---|---|---|---|
| `length` | `min`/`max`（非空白字符数） | 在区间内 | 区间各放宽 10%（至少 1 字） |
| `keyword` | `words`、`mode=all/any` | 原文包含全部/任一 | 去空白标点后包含 |
| `forbidden` | `words` | 原文不包含任何词 | 同严格 |
| `format` | `format=json`、`schema` | 整体可解析为 JSON 且满足 schema | 截取首个 `{` 到末个 `}` 后可解析且满足 schema |
| `count` | `unit=sentence/paragraph/char`、`expected` 或 `min`/`max` | 数量精确/在区间 | 区间放宽 10% |
| `paragraphs` | `n` | 空行分段数等于 n | 单换行分段数等于 n 或差 1 |
| `start` | `text` | 去首空白后以 text 开头 | 去空白标点后开头匹配 |
| `end` | `text` | 去尾空白后以 text 结尾 | 去空白标点后结尾匹配 |
| `language` | `lang=zh`、`min_ratio` | 汉字占非空白字符 ≥ 0.5 | ≥ 0.3 |
| `case` | `mode=upper/lower` | 拉丁字母全部大写/小写 | ≥ 80% 符合 |
| `punctuation` | `mark`、`min`/`max` | 指定标点数量在区间 | 区间放宽 10% |
| `nth_paragraph_start` | `n`（1 起）、`text` | 第 n 段以 text 开头 | 按单换行分段后匹配 |
| `position` | `word`、`position=first_sentence/last_sentence` | 首/末句包含 word | 前/后两句包含 |
| `list` | `marker=ordered/unordered`、`min_items` | 列表项数 ≥ min_items | ≥ min_items−1 |
| `title` | `prefix`（默认 `# `） | 首个非空行以 prefix 开头 | 匹配 1–6 个 `#` 的标题 |
| `no_repeat` | `ngram`（默认 4）、`max_repeat`（默认 1） | 任意汉字 n-gram 出现次数 ≤ max_repeat | 改用 n+1-gram |

## 3. 判定约定

- `length` 与 `count(unit=char)` 统计**非空白字符**，中英文均按字符计。
- 句子切分：`。！？!?；;`；段落严格按空行切分，宽松按单换行切分。
- JSON 解析前先去掉最外层 Markdown 代码围栏；`schema` 支持 `type/properties/required/items/enum/const/minimum/maximum/minItems/maxItems`。
- `case` 只检查拉丁字母，数字与标点忽略；无拉丁字母视为失败。
- `no_repeat` 只统计汉字序列，忽略标点与空白。

## 4. 输出指标

`src/checker.py --report` 输出：

```json
{
  "n": 240,
  "strict_acc": 0.42,
  "loose_acc": 0.51,
  "by_type": {"length": {"n": 15, "strict_acc": 0.6, "loose_acc": 0.73}}
}
```

`by_type` 用于定位“哪类约束难”，是错误分析的主表。

## 5. 版本与变更

- v0 固定 16 类；新增类型必须同时补 `VERIFIERS`、单元测试与本表。
- 修改判定语义需升版本号，并在 `docs/results/` 记录对历史结果的影响。
- 训练数据过滤与测试集评测必须使用同一版本检查器。
