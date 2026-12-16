# openpi 环境安装配置

## 本机现状（参考）

- `uv` 已安装（`~/.local/bin/uv`）
- 项目要求 **Python ≥ 3.11**（`.python-version` 为 `3.11`），由 `uv` 自动创建，不必使用 conda base 的 3.13
- `third_party/libero` 已就绪（commit `f78abd6`，与 openpi 锁定版本一致）
- `third_party/aloha` 若为空且不做 ALOHA 相关示例，可先不管
- GPU：RTX 4090 可做推理；LoRA 微调需尽量腾空 24GB 显存；全量微调单卡不够

## 前置：submodule

```bash
cd ~/stephen/01-code/openpi

# 新 clone 时推荐：
# git clone --recurse-submodules <repo-url>

# 已有仓库时：
git submodule update --init --recursive
```

本机若 GitHub 直连困难，`libero` 可手动放到 `third_party/libero` 并 checkout 到：

```text
f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
```

## 主环境安装（训练 / 推理）

仓库用 [uv](https://docs.astral.sh/uv/) 管理依赖。在仓库根目录执行：

```bash
cd ~/stephen/01-code/openpi

# 1) 创建 .venv 并同步依赖（拉 LeRobot 时跳过 LFS 大文件）
GIT_LFS_SKIP_SMUDGE=1 uv sync

# 2) 以可编辑模式安装本仓库
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

`GIT_LFS_SKIP_SMUDGE=1` 是必须的：openpi 依赖从 git 拉取 LeRobot，跳过 LFS 大文件才能顺利安装。

### 激活与验证

```bash
source .venv/bin/activate

# 或不用 activate：
uv run python -c "import openpi, jax, torch; print('ok')"
uv run python -c "import jax; print(jax.devices())"
```

### 网络说明

`uv sync` 会访问 GitHub（如 `lerobot`）。本机直连 `github.com:443` 可能超时，需：

- 配置可用的 HTTP/HTTPS 代理，或
- 为 git 配置镜像后再执行 `uv sync`

## 可选：LIBERO 仿真评测环境

主环境只负责策略服务；跑 LIBERO benchmark 还需单独环境（官方示例用 Python 3.8，见 `examples/libero/README.md`）。

```bash
cd ~/stephen/01-code/openpi

uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate

uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match

uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero
```

也可用 Docker：`docs/docker.md`、`examples/libero/compose.yml`。

## 跑起来（冒烟）

```bash
cd ~/stephen/01-code/openpi

# 起策略服务（默认会按需下载 checkpoint 到 ~/.cache/openpi）
uv run scripts/serve_policy.py --env LIBERO
```

微调示例（需足够显存）：

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite
```

可用显存对照（官方 README）：

| 模式 | 显存需求 | 示例 GPU |
|------|----------|----------|
| Inference | > 8 GB | RTX 4090 |
| Fine-Tuning (LoRA) | > 22.5 GB | RTX 4090 |
| Fine-Tuning (Full) | > 70 GB | A100 80GB / H100 |

## 相关路径

| 路径 | 说明 |
|------|------|
| `.venv/` | uv 创建的主环境 |
| `third_party/libero` | LIBERO 仿真源码 |
| `examples/libero/` | LIBERO 评测示例与独立 venv |
| `~/.cache/openpi` | 默认 checkpoint / 资源缓存（可用 `OPENPI_DATA_HOME` 覆盖） |
| `/data/ubuntu/stephen/03-dataset/libero` | 本机已有的 LeRobot 格式 LIBERO 训练数据（约 33GB） |
