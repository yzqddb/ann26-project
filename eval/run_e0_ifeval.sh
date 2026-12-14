#!/usr/bin/env bash
# E0：Qwen2.5-7B-Instruct 英文 IFEval 零样本基线
# 用法：
#   bash eval/run_e0_ifeval.sh                 # 全量 541 条
#   LIMIT=20 bash eval/run_e0_ifeval.sh        # 冒烟
#   MODEL=/path/to/model OUT=/data/outputs/xxx bash eval/run_e0_ifeval.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate.sh

MODEL="${MODEL:-/data/models/Qwen2.5-7B-Instruct-ms}"
OUT="${OUT:-/data/outputs/e0_ifeval}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LIMIT="${LIMIT:-}"

args=(
  --model hf
  --model_args "pretrained=${MODEL},dtype=bfloat16,trust_remote_code=True"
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
lm_eval "${args[@]}"
