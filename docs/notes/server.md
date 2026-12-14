# server-4090 环境记录

> 最后更新：2026-12-14 18:45（Asia/Shanghai）

## 基本信息

| 项 | 值 |
|---|---|
| 主机 | `server-4090`（`ecs-yojqnghe`），Ubuntu 22.04.5，内核 5.15 |
| GPU | RTX 4090 24GB，驱动 525.105.17，CUDA 12.0 |
| CPU / 内存 | 10 vCPU / 31GB |
| 系统盘 | 49GB（可用约 34GB） |
| 数据盘 | `/dev/vdb` 150GB，ext4，UUID `b1082533-076f-491c-9226-9ad33853f4a6`，挂载 `/data` |
| 用户 | `ubuntu`，sudo 免密 |

`/data` 已写入 `/etc/fstab`（`UUID=... /data ext4 defaults,nofail 0 2`），重启自动挂载。目录约定：

```
/data/hf              # HF_HOME
/data/pip-cache       # PIP_CACHE_DIR
/data/tmp             # TMPDIR
/data/projects        # 代码仓库
/data/models          # 模型权重
/data/datasets        # 数据集
/data/outputs         # 训练输出/评测结果
```

## 代码与 Python

```bash
cd /data/projects/ann26-project
source scripts/activate.sh   # 设置 HF_ENDPOINT / HF_HOME / TMPDIR 并激活 venv
```

- 仓库通过 GitHub SSH 部署密钥 clone；`github.com` 的 HTTPS 被墙，SSH 22 可用。
- venv：`/data/conda-envs/ann26`（Python 3.10.12）。
- 已安装：torch 2.5.1+cu121、transformers 4.46.3、datasets 3.1.0、accelerate 1.1.1、peft 0.13.2、trl 0.12.1、bitsandbytes 0.44.1、lm-eval 0.4.5、vllm 0.6.4.post1。

## 网络

| 目标 | 状态 | 处理 |
|---|---|---|
| huggingface.co | 直连超时 | `HF_ENDPOINT=https://hf-mirror.com` |
| hf-mirror.com | 可访问，约 2MB/s | 小文件可用；大模型优先 ModelScope |
| PyPI | 可访问但慢 | `pip` 已配清华源 |
| github.com HTTPS | 超时 | 走 SSH |
| modelscope.cn | 可访问，约 3MB/s | `modelscope download` |

## 模型下载

Qwen2.5-7B-Instruct 正在通过 ModelScope 下载到 `/data/models/Qwen2.5-7B-Instruct-ms`（2026-12-14 18:43 启动，约 15GB，预计 1–1.5 小时）。完成后校验文件，再作为 E0 基线模型。

```bash
# 断点续传
source scripts/activate.sh
modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir /data/models/Qwen2.5-7B-Instruct-ms
```

## 常用检查

```bash
nvidia-smi
df -hT /data
free -h
```
