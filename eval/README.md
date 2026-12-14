# 评测

## E0：英文 IFEval 零样本基线

脚本：`eval/run_e0_ifeval.sh`

```bash
cd /data/projects/ann26-project
bash eval/run_e0_ifeval.sh                 # 全量 541 条
LIMIT=20 bash eval/run_e0_ifeval.sh        # 冒烟
```

- 模型：`/data/models/Qwen2.5-7B-Instruct-ms`（Qwen2.5-7B-Instruct）
- 后端：vLLM（默认，`BACKEND=vllm`），bf16，`gpu_memory_utilization=0.85`；`BACKEND=hf` 可切回 transformers
- batch size：vLLM 默认 `auto`，HF 默认 4（`BATCH_SIZE` 可覆盖）
- 统一使用 `--apply_chat_template`，基线与微调模型保持同一评测协议
- 输出：`/data/outputs/e0_ifeval/`，含聚合指标与逐样本 JSONL

指标（lm-eval 自动输出）：

| 指标 | 含义 |
|---|---|
| `prompt_level_strict_acc` | 一条 prompt 的全部约束都严格通过 |
| `inst_level_strict_acc` | 单条约束严格通过率 |
| `prompt_level_loose_acc` | 宽松判定下整条 prompt 通过率 |
| `inst_level_loose_acc` | 宽松判定下单条约束通过率 |

后续 E2/E5 用同一脚本换 `MODEL` 与 `OUT` 即可，中文评测另行封装。
