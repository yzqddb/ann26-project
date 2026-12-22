# 报告骨架（中文 LaTeX，v2 终稿版）

## 题目（暂定）

中文可验证指令遵循的同规模自验证闭环：确定性规则过滤与在线偏好优化的实证研究

## 核心论点

在单个 ≤7B 开源模型（`Qwen2.5-7B-Instruct`，零人工标注、无强教师）上，用确定性 Python 规则验证器构建中文可验证约束闭环是成立的，但效果高度依赖**反馈利用方式**与**数据构造严谨性**：
1. **无过滤自生成 SFT（`E5_v2`）会伤害严格指令遵循**（在 `zh-test v1.1` 与零重叠 `zh-test-ood` 上均低于零样本基座 `E0`，并损伤未见 held-out 约束）；
2. **程序化严格过滤（`E2_v2`）带来显著正向收益**（双 seed 相对 `E5_v2` 在 `zh-test v1.1` `+5.83pt`、在 `zh-test-ood` `+7.00pt`，95% CI 均不跨 0）；
3. **同题正负对在线 DPO（`E0→DPO`）显著优于纯正例拒绝采样 SFT**：仅用 691 道混合结果题就在零模板重叠的 `zh-test-ood` 上比基座提升 **`+15.67pt`**（`48.33 → 64.00`）、比 1,600 题 `E2_v2` 提升 **`+9.00pt`**（CI `[+4.83, +13.33]`），在 `zh-test v1.1` 上达到 **`91.88%`**（`+7.29pt`），同时修复了 `count` 与 `no_repeat` 短板，且在英文 `IFEval` 与 `GSM8K` 上无退化。对照 `E2_hard` 进一步表明该增益由“难题筛选”与“负边界对比信号”共同贡献。

## 章节结构

1. **引言**
   - IFEval 将“可程序验证的约束”转化为客观评测；中文侧缺少同构基准与无人工标注的自提升验证。
   - 研究问题：RQ1（同级闭环主效应）、RQ2（过滤是否必要）、RQ3（过滤 SFT vs 同题正负对 DPO）、RQ4（跨主题/跨句式/未见约束泛化与防退化）。
   - 核心贡献：冻结版 `checker v1.1/v2` 与显式冲突互斥矩阵；零 13-gram 重叠的 `zh-test-ood`（300 条含 3 类 held-out 约束）；双 seed 受控消融（`E0 / E5_v2 / E2_v2 / E2_hard / E_DPO`）及 v1→v2 工程排雷复盘。
2. **相关工作**
   - IFEval / 多语言指令遵循评测；AutoIF / ReST / STaR / DecIF；QLoRA 与 on-policy DPO。
   - 范围界定：本工作采用手写规则验证器 + 结构化多模板 prompt + 同规模 7B 自生成回答，属于确定性验证器驱动的 ReST/DPO 实证研究。
3. **方法**
   - 约束体系与检查器版本演进：`v1.1`（16 类）→ `v2`（8 项漏洞修复 + 内容卫生门控 + 3 类零词典 held-out 约束 `no_digits`/`separator`/`no_english`）及冲突互斥表（见 `docs/spec/constraints_v2.md`）。
   - 自生成与解耦数据构造：48 主题 2,400 题 × `n=4` 独立采样（修复 vLLM `n>1` RNG 复用 bug + 多样性熔断门控）；1:1 唯一题对齐导出 `E2_v2`（1,600）、`E5_v2`（无条件 1,600，重叠率 20.31%）、`E2_hard`（691）与 `E_DPO`（同批 691 对）。
   - 训练目标：4-bit NF4 QLoRA SFT vs on-policy `E0→DPO`（`ref_model=None` 复用基座、`beta=0.1`）。
4. **实验设置**
   - 基座与算力（`Qwen2.5-7B-Instruct`，Colab Pro+ 1×L4 24GB）；CPU `bf16` 合并 LoRA 后纯 vLLM 统一评测。
   - 四轨评测：`zh-test v1.1`（240，含二次 `temp=0` 确定性验证）、`zh-test-ood`（300，13-gram 重叠 0.0%）、英文 `IFEval`（541）、`GSM8K`（200 题通用推理回归）。
   - 统计协议：双 seed（42/43）逐题均值 20k 配对 bootstrap（绝不将 K×N 当独立样本）+ 单 seed 精确 McNemar 检验。
5. **主实验结果与消融**
   - 表 1：双 seed 主结果表（`E0 / E5_v2 / E2_v2 / E2_hard / E_DPO` × 4 基准）+ 图 1（双 seed 主对比柱状/散点图）。
   - RQ2 消融（过滤价值）：`E2_v2` vs `E5_v2` 双 seed 显著领先（`+5.83pt` / `+7.00pt`）。
   - RQ3 消融（难题筛选 vs 负边界信号）：`E2_v2` → `E2_hard`（`+3.00pt`）→ `E_DPO`（再增 `+4.67pt` strict / `+5.00pt` loose）。
   - RQ4 泛化：图 2（`zh-test-ood` 5 子集拆解，`multi_3c` 从 32.4% 提至 52.4%，3 类 held-out 表现）。
6. **错误分析、质量审计与工程复盘**
   - 图 3：分类型 strict Δ 热力图（展示 `count` 60.0→66.7 与 `no_repeat` 60.0→80.0 的修复）。
   - 图 4：防“格式刷”检查（`distinct-4` 0.76–0.78、输出长度分布与典型案例对比）。
   - 工程方法论复盘（简短独立小节）：记录 v1 中 vLLM `n=2` 同种子退化导致 `sft_2k == raw_2k` 的排雷过程，说明采样多样性门控与人工校准的必要性。
7. **讨论与局限**
   - 单基座（Qwen2.5-7B-Instruct）、2 seeds 方差诊断规模、结构化模板 prompt 与真实开放对话的差距、`heldout_separator` 在 strict 下仍偏低（16.7%）说明格式细节仍需显式覆盖。
8. **结论**
   - 同规模 7B 规则自验证闭环成立；过滤是底线，利用失败样本构造同题负边界做在线 DPO 在样本效率与 OOD 泛化上均显著优于纯正例拒绝采样 SFT。

## 图表清单（由 `scripts/plot_results.py` 自动生成至 `docs/report/figures/`）

- `fig1_main_comparison.pdf`：五组模型在 `zh-test v1.1`、`zh-test-ood`、英文 `IFEval` 上的双 seed 主对比图。
- `fig2_ood_splits.pdf`：`zh-test-ood` 5 子集（`multi_2c` / `multi_3c` / `no_digits` / `no_english` / `separator`）strict 通过率对比图。
- `fig3_type_delta_heatmap.pdf`：各约束类型相对 `E0` 基座的 strict Δ 热力图。
- `fig4_length_and_quality.pdf`：`zh-test-ood` 输出字符数分布与 `distinct-4` 退化检查图。

## 写作与交付排期（12/23–12/31）

- 12/23–12/25：搭建 `docs/report/main.tex` 初稿（引言、方法、实验设置、主结果填表与插图）；
- 12/26–12/28：错误分析案例、讨论与结论统稿，交叉审校；
- 12/29–12/30：制作海报、核对代码与 HuggingFace LoRA 权重复现说明；
- 12/31：终稿提交。
