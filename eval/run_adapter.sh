#!/usr/bin/env bash
# 用训练好的 LoRA adapter 评测中文约束集与英文 IFEval。
# 用法：
#   TAG=e2 bash eval/run_adapter.sh
#   TAG=e5 ADAPTER=/data/outputs/e5_lora bash eval/run_adapter.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate.sh

MODEL="${MODEL:-/data/models/Qwen2.5-7B-Instruct-ms}"
TAG="${TAG:-e2}"
ADAPTER="${ADAPTER:-/data/outputs/${TAG}_lora}"
OUT="${OUT:-/data/outputs/${TAG}_eval}"
BATCH_SIZE="${BATCH_SIZE:-auto}"

if [ ! -f "${ADAPTER}/adapter_config.json" ]; then
  echo "adapter not found: ${ADAPTER}" >&2
  exit 1
fi
mkdir -p "${OUT}"

echo "== zh-test: ${TAG} =="
python -m src.generate \
  --input data/zh_test/zh_test.jsonl \
  --output "${OUT}/zh.jsonl" \
  --temperature 0 --max-tokens 512 \
  --adapter "${ADAPTER}"
python -m src.checker \
  --input "${OUT}/zh.jsonl" \
  --output "${OUT}/zh_judged.jsonl" \
  --report "${OUT}/zh_report.json"

echo "== IFEval: ${TAG} =="
lm_eval \
  --model vllm \
  --model_args "pretrained=${MODEL},dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,trust_remote_code=True,lora_local_path=${ADAPTER},enable_lora=True,max_lora_rank=16" \
  --tasks ifeval \
  --apply_chat_template \
  --batch_size "${BATCH_SIZE}" \
  --output_path "${OUT}/ifeval" \
  --log_samples
