# 中文可验证约束规范 v2（冻结版）

> 状态：冻结（2026-12-22，在全部 v2 训练与评测运行前锁定，无事后修改）。  
> 实现：`src/checker.py`（`--version v2`）；冲突校验：`src/build_prompts_v2.py`（`validate_constraints`）；单测：`tests/test_v2_pipeline.py`。

## 1. 版本隔离原则

- **`v1.1`（冻结）**：仅用于历史 `data/zh_test/zh_test.jsonl`（240 条）评测，保持与 `E0` 历史基线严格可比。
- **`v2`（冻结）**：用于 v2 训练数据过滤（`src/filter.py --version v2`）与受控 OOD 评测集 `data/zh_test/zh_test_ood.jsonl`（300 条）。

## 2. 相对 v1.1 的 8 项验证器修复

| 项目 | v1.1 问题 | v2 修正实现 |
| --- | --- | --- |
| 引号切句 | `“春天来了。”` 按 `[。！？!?]+` 切分产生残留 `”`，1 句误算 2 句且破坏 `last_sentence` | `split_sentences_v2` 将紧跟句末标点的 `”’』」)）"'` 归并回前一句，忽略无实质字符碎片 |
| `count(paragraph)` | 题面未写空行分段时 loose 仍强制按 `\n\n` 切分；`expected=1` 时 loose 下界为 0 | loose 改用单换行 `loose_paragraphs`；`expected>=1` 时 loose 下界强制 `>=1` |
| `case` | 纯中文题面无字母假阴性，末尾加 1 个字母即可作弊 | v2 题面明确要求完整英文句；`v_case` 要求至少 5 个拉丁字母 |
| `no_repeat` | `<5` 字空串白嫖通过；全局去标点拼接产生跨句伪 4-gram | `<20` 汉字直接判 fail；按非汉字边界分段后再抽 4-gram（loose 查 5-gram ≤ 1） |
| `list` | 强制 `、` 后有空格误杀 `1、苹果`；允许空项和 `1. a / 1. b` 重复编号 | 兼容 `1、项目` 无空格；要求每项正文 ≥2 非空字符；有序列表禁止重复编号 |
| `format(json)` | `check_item` 全局去围栏放过 ```` ```json ````；允许空字符串值 | strict 禁止代码围栏（loose 允许）；要求 Schema 字符串字段 `len(strip()) >= 1` |
| `punctuation` | 连打 `！！！` 计为 3 次；loose 不兼容半角 `!`/`?` | 折叠连续相同标点后计数；loose 统一全半角 `!`/`！`、`?`/`？` |
| 内容卫生门控 | 仅输出 `谢谢。` 等极短文本即可过 `end`/`start` | 非 `format`/`case` 题要求正文不少于 10 个非空白字符 |

## 3. 新增 3 类 Held-Out 未见约束（仅出现在 `zh-test-ood`）

| type | 参数 | 严格判定 | 宽松判定 | 搭配主题与互斥 |
| --- | --- | --- | --- | --- |
| `no_digits` | 无 | 全文不含 `[0-9０-９]` | 同严格 | 搭配预算/日程/配比/朝代等数字敏感主题；互斥 `list(ordered)`、`format` |
| `separator` | `sep`（默认 `---`）、`n` | 按独立行 `\n[ \t]*---[ \t]*\n` 切分恰好 `n` 个非空部分 | 按任意 `---` 切分恰好 `n` 部分 | 互斥 `paragraphs`、`count(paragraph)`、`nth_paragraph_start`、`list`、`format` |
| `no_english` | 无 | 全文不含 `[A-Za-z]` | 同严格 | 搭配智能手机/云计算/路由/芯片/开源等科技主题；互斥 `case`、`format` |

## 4. 显式多约束冲突互斥矩阵（`validate_constraints`）

- **独占类型**：`format`、`case`、`language` 不与其它类型组合。
- **硬互斥对**：`start ⊥ title`；`paragraphs ⊥ count(paragraph)`；`title ⊥ {paragraphs, count(paragraph), nth_paragraph_start}`；`end ⊥ position(last_sentence)`；`list ⊥ {count(sentence), paragraphs, count(paragraph), nth_paragraph_start}`；`no_repeat ⊥ 4字及以上主题名`。
- **参数相容性**：`punctuation(min=m)` 要求 `count(sentence) >= m`；`position` 组合句数要求 `>= 3`；`length` 上下界与句数/段数/列表项数范围相容；程序化断言 `forbidden` 词不得与主题名及任何正约束目标串存在子串包含。
