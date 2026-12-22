#!/usr/bin/env bash
# 在 server-4090 上使用：source scripts/activate.sh
# 统一 HuggingFace / pip / 临时目录到数据盘，并激活项目 venv。
# 在 Colab 或无 /data 盘的环境中自动跳过 /data 与 hf-mirror 覆盖。

if [ -d "/data" ]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  export HF_HOME="${HF_HOME:-/data/hf}"
  export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/data/pip-cache}"
  export TMPDIR="${TMPDIR:-/data/tmp}"
  export NLTK_DATA="${NLTK_DATA:-/data/nltk_data}"

  ANN26_VENV="${ANN26_VENV:-/data/conda-envs/ann26}"
  if [ -f "${ANN26_VENV}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${ANN26_VENV}/bin/activate"
  fi
fi
