#!/usr/bin/env bash
# E0：Qwen2.5-7B-Instruct 英文 IFEval 零样本基线
# 用法：
#   bash eval/run_e0_ifeval.sh                 # 全量 541 条
#   LIMIT=20 bash eval/run_e0_ifeval.sh        # 冒烟
#   BACKEND=hf bash eval/run_e0_ifeval.sh      # 改用 transformers 后端
#   MODEL=/path/to/model OUT=/data/outputs/xxx bash eval/run_e0_ifeval.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate.sh

MODEL="${MODEL:-/data/models/Qwen2.5-7B-Instruct-ms}"
OUT="${OUT:-/data/outputs/e0_ifeval}"
BACKEND="${BACKEND:-vllm}"
BATCH_SIZE="${BATCH_SIZE:-auto}"
LIMIT="${LIMIT:-}"

if [ "${BACKEND}" = "vllm" ]; then
  model_args="pretrained=${MODEL},dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,trust_remote_code=True"
else
  model_args="pretrained=${MODEL},dtype=bfloat16,trust_remote_code=True"
  [ "${BATCH_SIZE}" = "auto" ] && BATCH_SIZE=4
fi

args=(
  --model "${BACKEND}"
  --model_args "${model_args}"
  --tasks ifeval
  --apply_chat_template
  --batch_size "${BATCH_SIZE}"
  --output_path "${OUT}"
  --log_samples
)
if [ -n "${LIMIT}" ]; then
  args+=(--limit "${LIMIT}")
fi

mkdir -p "${OUT}"
echo "backend=${BACKEND} model=${MODEL} out=${OUT} batch_size=${BATCH_SIZE} limit=${LIMIT:-full}"
lm_eval "${args[@]}"
