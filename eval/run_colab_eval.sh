#!/usr/bin/env bash
# 在 Colab L4 上统一评测一个模型（基座或 LoRA adapter）：
#   1) 若指定 ADAPTER，先在 CPU 上以 bf16 合并到 /content/merged_${TAG}；
#   2) 用纯 vLLM 评测 zh-test v1.1 (240)、zh-test-ood v2 (300)、英文 IFEval (541, max_model_len=4096)；
#   3) 可选跑 C-Eval 子集做通用中文能力回归检查；
#   4) 清理临时合并权重，保留全部 JSONL / JSON 报告到 OUT。
#
# 用法：
#   TAG=e0 OUT=/content/drive/MyDrive/ann26_v2/eval_e0 bash eval/run_colab_eval.sh
#   TAG=e2_s42 ADAPTER=/content/drive/MyDrive/ann26_v2/e2_s42 OUT=/content/drive/MyDrive/ann26_v2/eval_e2_s42 bash eval/run_colab_eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY_VLLM="${PY_VLLM:-/content/venv_vllm/bin/python}"
LM_EVAL="${LM_EVAL:-/content/venv_vllm/bin/lm_eval}"
PY_TRAIN="${PY_TRAIN:-/content/venv_train/bin/python}"

BASE_MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
TAG="${TAG:?TAG is required}"
ADAPTER="${ADAPTER:-}"
OUT="${OUT:?OUT is required}"
RUN_CEVAL="${RUN_CEVAL:-1}"
CEVAL_LIMIT="${CEVAL_LIMIT:-20}"

mkdir -p "${OUT}"

EVAL_MODEL="${BASE_MODEL}"
MERGED_DIR=""
if [ -n "${ADAPTER}" ]; then
  MERGED_DIR="/content/merged_${TAG}"
  echo "== Merging ${ADAPTER} -> ${MERGED_DIR} (CPU bf16) =="
  "${PY_TRAIN}" scripts/merge_lora.py --base "${BASE_MODEL}" --adapter "${ADAPTER}" --out "${MERGED_DIR}"
  EVAL_MODEL="${MERGED_DIR}"
fi

cleanup() {
  if [ -n "${MERGED_DIR}" ] && [ -d "${MERGED_DIR}" ]; then
    echo "== Cleaning up ${MERGED_DIR} =="
    rm -rf "${MERGED_DIR}"
  fi
}
trap cleanup EXIT

echo "== [1/4] zh-test v1.1 (240): ${TAG} =="
"${PY_VLLM}" -m src.generate \
  --model "${EVAL_MODEL}" \
  --input data/zh_test/zh_test.jsonl \
  --output "${OUT}/zh_v11.jsonl" \
  --temperature 0 --max-tokens 512 --max-model-len 2048 --overwrite
"${PY_VLLM}" -m src.checker \
  --input "${OUT}/zh_v11.jsonl" \
  --output "${OUT}/zh_v11_judged.jsonl" \
  --report "${OUT}/zh_v11_report.json" \
  --version v1.1

echo "== [2/4] zh-test-ood v2 (300): ${TAG} =="
"${PY_VLLM}" -m src.generate \
  --model "${EVAL_MODEL}" \
  --input data/zh_test/zh_test_ood.jsonl \
  --output "${OUT}/zh_ood.jsonl" \
  --temperature 0 --max-tokens 512 --max-model-len 2048 --overwrite
"${PY_VLLM}" -m src.checker \
  --input "${OUT}/zh_ood.jsonl" \
  --output "${OUT}/zh_ood_judged.jsonl" \
  --report "${OUT}/zh_ood_report.json" \
  --version v2

echo "== [3/4] English IFEval (541, max_model_len=4096): ${TAG} =="
"${LM_EVAL}" \
  --model vllm \
  --model_args "pretrained=${EVAL_MODEL},dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,trust_remote_code=True" \
  --tasks ifeval \
  --apply_chat_template \
  --batch_size auto \
  --output_path "${OUT}/ifeval" \
  --log_samples

if [ "${RUN_CEVAL}" = "1" ]; then
  echo "== [4/4] C-Eval general-capability check (limit=${CEVAL_LIMIT}/subject): ${TAG} =="
  "${LM_EVAL}" \
    --model vllm \
    --model_args "pretrained=${EVAL_MODEL},dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,trust_remote_code=True" \
    --tasks ceval-valid_computer_network,ceval-valid_operating_system,ceval-valid_college_economics,ceval-valid_high_school_chinese,ceval-valid_middle_school_history,ceval-valid_high_school_physics,ceval-valid_high_school_biology,ceval-valid_modern_chinese_history,ceval-valid_logic,ceval-valid_law \
    --limit "${CEVAL_LIMIT}" \
    --batch_size auto \
    --output_path "${OUT}/ceval"
fi

echo "== Eval done for ${TAG}: ${OUT} =="
