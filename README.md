# ann26-project

清华大学《人工神经网络》（2026）课程大作业：**中文可验证指令遵循的同规模自验证闭环（拒绝采样 SFT vs. 在线自生成 DPO）**。

在单个 ≤7B 开源模型（`Qwen2.5-7B-Instruct`，零人工标注、无更强教师模型）上，使用确定性 Python 规则验证器构建中文可验证约束体系，受控检验**程序化过滤（SFT）**与**同题正负偏好对比（on-policy DPO）**在历史中文测试集、零模板重叠 OOD / 未见约束集、英文 IFEval 与通用数学推理（GSM8K）上的表现。

---

## 核心结果速览（v2 双 seed 42 / 43）

完整统计检验（20k 逐题均值配对 bootstrap 95% CI、精确 McNemar 检验、OOD 5 子集拆解与 `distinct-4` 防退化指标）见 [docs/results/v2_main.md](docs/results/v2_main.md)。撰写最终报告、海报与演讲稿的详细素材、口径说明和“主张—证据—限定”表见 [docs/report/summary.md](docs/report/summary.md)。

| 实验 | 训练数据与方法 | `zh-test v1.1` (240) strict (s42 / s43 → 均值) | `zh-test-ood` (300) strict (s42 / s43 → 均值) | 英文 `IFEval` (541) strict / loose (均值) | `GSM8K` (n=200, flex) |
| --- | --- | --- | --- | --- | ---: |
| `E0` | 零样本基座 | `84.58` | `48.33` | `72.64 / 74.31` | 75.5 |
| `E5_v2` | 1,600 题真无过滤 SFT | `82.08 / 83.33` → **82.71** | `46.67 / 49.33` → **48.00** | `71.26 / 72.92` | 75.5 |
| `E2_v2` | 1,600 题严格过滤 SFT | `89.17 / 87.92` → **88.54** | `55.00 / 55.00` → **55.00** | `71.26 / 73.38` | 76.5 |
| `E2_hard` | 691 混合难题 `chosen` SFT (s42) | `89.58` | `58.00` | `71.72 / 74.31` | — |
| **`E_DPO`** | 同批 691 题 on-policy `E0→DPO` | `90.42 / 93.33` → **91.88** | `62.67 / 65.33` → **64.00** | **`71.54 / 74.86`** | **76.5** |

- **过滤必要性**：`E2_v2 - E5_v2` 在 `zh-test v1.1` strict `+5.83pt`（95% CI `[+2.29, +9.38]`）、`zh-test-ood` strict `+7.00pt`（`[+3.17, +11.00]`）。
- **负边界信号优势**：`E_DPO - E2_v2` 在 `zh-test v1.1` strict `+3.33pt`（`[+0.62, +6.25]`）、`zh-test-ood` strict `+9.00pt`（`[+4.83, +13.33]`）；相对基座 `E0` 在零重叠 OOD 集上 strict `+15.67pt`（`[+11.00, +20.50]`）。
- **无明显遗忘**：`GSM8K`（`76.5%` vs `75.5%`）与英文 `IFEval`（loose `74.86%` vs `74.31%`）均未见退化。
- **开源权重**：最佳单卡 LoRA 权重（`E_DPO` seed 43）已发布至 HuggingFace Hub：[Flockenwirbel/Qwen2.5-7B-Instruct-ZhIF-DPO-LoRA](https://huggingface.co/Flockenwirbel/Qwen2.5-7B-Instruct-ZhIF-DPO-LoRA)。

---

## 最终提交材料

- **课程报告（7 页，中文）**：[docs/report/main.pdf](docs/report/main.pdf)；LaTeX 源文件 [docs/report/main.tex](docs/report/main.tex)。
- **展示海报（A0 竖版）**：[docs/poster/poster.pdf](docs/poster/poster.pdf)；LaTeX 源文件 [docs/poster/poster.tex](docs/poster/poster.tex)。
- **答辩用详细素材**：[docs/report/summary.md](docs/report/summary.md)（主张—证据—限定、讲稿提纲、数字口径）。
- 报告与海报的图表均由 [scripts/plot_results.py](scripts/plot_results.py) 从 v2 评测 JSON/JSONL 自动生成；模板分别保留在 `docs/report/template/` 与 `docs/poster/template/`。
- 作者栏中的成员姓名与学号仍需按实际名单替换（`docs/report/main.tex` 与 `docs/poster/poster.tex` 的 `\author`）。

---

## 仓库结构

```text
ann26-project/
├── src/
│   ├── checker.py            # 规则验证器（支持 --version v1.1 冻结口径 与 v2 修订+held-out 口径）
│   ├── build_prompts_v2.py   # v2 训练 prompt 生成器（48 主题、冲突互斥表、参数相容性校验）
│   ├── build_ood_test.py     # zh-test-ood（300 条：210 多约束 + 90 held-out，与训练集 0% 13-gram 重叠）
│   ├── generate.py           # vLLM 批量采样（n=1 展开+独立 seed、分块断点续跑、多样性熔断门控）
│   ├── filter.py             # v2 过滤与四组对齐数据集构造（E2_v2 / E5_v2 / E2_hard / E_DPO）
│   ├── train_sft.py          # 4-bit QLoRA SFT 训练（bf16、断点续训）
│   ├── train_dpo.py          # 4-bit QLoRA On-Policy DPO 训练（ref_model=None + 预计算 ref logprobs）
│   ├── io_utils.py           # 标准库 JSON / JSONL 读写工具
│   ├── train_utils.py        # SFT / DPO 共用 QLoRA 加载、checkpoint 续训与参数兼容工具
│   ├── zh_data.py            # 历史 zh-test v1.1（240 条）生成器
│   └── build_prompts.py      # 历史 v0 训练 prompt 生成器（保留供 v1 复盘）
├── data/zh_test/
│   ├── zh_test.jsonl         # 冻结版中文测试集 v1.1（240 条）
│   └── zh_test_ood.jsonl     # 冻结版 OOD + held-out 测试集 v2（300 条）
├── eval/
│   ├── run_colab_eval.sh     # v2 统一评测脚本（CPU bf16 合并 LoRA → vLLM 评测 zh_v11 / zh_ood / IFEval）
│   ├── run_e0_ifeval.sh      # 历史 E0 基线脚本
│   └── run_adapter.sh        # 历史 adapter 评测脚本
├── scripts/
│   ├── merge_lora.py         # CPU bf16 LoRA 权重合并
│   ├── analyze_v2.py         # 精确 McNemar 检验、20k 配对 bootstrap、distinct-4
│   ├── plot_results.py       # 从评测 JSON 自动生成报告/海报矢量图（PDF/PNG）
│   ├── activate.sh           # server-4090 环境脚本（无 /data 时自动跳过）
│   ├── rejudge_zh.py         # v1.1 缓存输出重判脚本
│   └── build_e7_data.py      # 历史 E7 count 过采样脚本
├── tests/
│   ├── test_checker.py       # checker v1.1 单元测试（17 项）
│   └── test_v2_pipeline.py   # checker v2、冲突矩阵、零重叠、filter 解耦单测（12 项）
├── docs/
│   ├── proposal/             # 开题报告 LaTeX
│   ├── plan/workplan.md      # 工作计划
│   ├── spec/                 # constraints_v0.md 与 constraints_v2.md
│   ├── results/              # v2_main.md（主结论）及历史 v1 复盘记录（e0/e2/e5/e7/main/calibration/error_analysis）
│   ├── report/               # 最终报告 main.tex/main.pdf、summary.md、outline.md 与 figures/
│   └── poster/               # A0 海报 poster.tex/poster.pdf、figures/ 与模板
├── requirements-train.txt    # 训练环境依赖（torch/transformers/peft/trl/bitsandbytes）
└── requirements-vllm.txt     # 推理与评测环境依赖（vllm/lm-eval[ifeval]）
```

---

## 快速复现

### 1. 环境安装与单元测试（本地 CPU 可跑）

建议将推理评测与训练拆为两个独立 venv，避免 `vllm` 与 `bitsandbytes`/`trl` 依赖冲突：

```bash
uv venv .venv_vllm --python 3.11 && uv pip install --python .venv_vllm/bin/python -r requirements-vllm.txt
uv venv .venv_train --python 3.11 && uv pip install --python .venv_train/bin/python -r requirements-train.txt
python3 -m unittest discover -s tests -v
```

### 2. v2 完整实验流程（单卡 24GB GPU，如 L4 / 4090）

```bash
# 1) 生成 2,400 条训练 prompt
python -m src.build_prompts_v2 --n 2400 --seed 2026 --out work/prompts_v2_2400.jsonl

# 2) n=4 独立采样（共 9,600 条候选，含分块续跑与多样性门控）
python -m src.generate --model Qwen/Qwen2.5-7B-Instruct \
  --input work/prompts_v2_2400.jsonl --output work/gen_v2_n4.jsonl \
  --temperature 0.8 --n 4 --max-tokens 512 --max-model-len 2048 --chunk-size 250 --seed 7

# 3) v2 过滤并导出四组对齐数据集（E2_v2 / E5_v2 / E2_hard / E_DPO）
python -m src.filter --input work/gen_v2_n4.jsonl \
  --sft-out work/sft_v2_1600.jsonl --raw-out work/raw_v2_1600.jsonl \
  --hard-sft-out work/hard_sft_v2.jsonl --dpo-out work/dpo_v2.jsonl \
  --report work/filter_report_v2.json --version v2 --n 1600 --seed 42

# 4) 训练（以 E2_v2 与 E_DPO 为例）
python -m src.train_sft --train work/sft_v2_1600.jsonl --output work/e2_v2_s42_lora \
  --epochs 2 --lr 2e-4 --max-len 1024 --batch-size 2 --grad-accum 8 --seed 42
python -m src.train_dpo --train work/dpo_v2.jsonl --output work/e_dpo_s42_lora \
  --epochs 1 --lr 5e-5 --beta 0.1 --max-len 1024 --batch-size 1 --grad-accum 16 --seed 42

# 5) 合并并评测（zh-test v1.1 + zh-test-ood + IFEval）
TAG=e_dpo_s42 ADAPTER=work/e_dpo_s42_lora OUT=work/eval_e_dpo_s42 RUN_CEVAL=0 bash eval/run_colab_eval.sh

# 6) 统计检验与自动出图
python scripts/analyze_v2.py --a work/eval_e_dpo_s42/zh_ood_judged.jsonl work/eval_e_dpo_s43/zh_ood_judged.jsonl \
  --b work/eval_e2_v2_s42/zh_ood_judged.jsonl work/eval_e2_v2_s43/zh_ood_judged.jsonl
python scripts/plot_results.py --results-dir local/v2_results --out-dir docs/report/figures
```
