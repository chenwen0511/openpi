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

### 本机实践：用本地 lerobot 跳过 GitHub

若 `uv sync` 卡在 `Updating https://github.com/huggingface/lerobot`（最后一包 228/229），可改用本地源：

1. 将本机 `~/stephen/01-code/lerobot` 检出到 openpi 锁定的 commit，放到 `third_party/lerobot`：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout ~/stephen/01-code/lerobot third_party/lerobot
cd third_party/lerobot
GIT_LFS_SKIP_SMUDGE=1 git checkout -f 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
cd ../..
```

2. 修改 `pyproject.toml` 中 `[tool.uv.sources]`：

```toml
lerobot = { path = "third_party/lerobot", editable = true }
```

3. 再执行 `GIT_LFS_SKIP_SMUDGE=1 uv sync`

验证通过示例：

```bash
uv run python -c "import openpi, jax, torch; print('ok')"
uv run python -c "import jax; print(jax.devices())"
# 期望输出含 ok 与 [CudaDevice(id=0)]
```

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

## 跑起来：策略服务（推理）

### 默认方式（会从 GCS 下载约 11.6 GiB）

```bash
cd ~/stephen/01-code/openpi

# 默认加载 pi05_libero，下载到 ~/.cache/openpi/.../pi05_libero
uv run scripts/serve_policy.py --env LIBERO
```

下载慢时可中断；本机已有可用权重时请用下一节。

### 推荐：使用本机已有权重（免下载）

权重目录：`/data/ubuntu/stephen/02-weight/`

| 路径 | 说明 |
|------|------|
| `checkpoints/jetson-pi-pi05/pi05_libero` | 约 12G，Orbax/`params`+`assets`，与官方 `gs://openpi-assets/checkpoints/pi05_libero` **元数据一致**，可直接给 openpi 用 |
| `checkpoints/jetson-pi-pi05/future_correction_module` | 约 157MB，**Jetson-PI 端侧专有**；原版 openpi `serve_policy` 不用 |
| `pi05_base` | 约 12G，π₀.₅ 底座 |
| `pi05_libero_finetuned_v044` | safetensors/LeRobot 格式，**不能**当 openpi JAX checkpoint |

说明：父目录叫 `jetson-pi-pi05` 是因为整包面向 [Jetson-PI](https://github.com/PKU-SEC-Lab/Jetson-PI) 论文；其中的 `pi05_libero/` 子目录是 Physical Intelligence 官方骨干权重（附带方便），不是另一套改写过的端侧专用格式。

启动命令：

```bash
cd ~/stephen/01-code/openpi

uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=/data/ubuntu/stephen/02-weight/checkpoints/jetson-pi-pi05/pi05_libero
```

### 如何判断服务已起来

日志出现类似内容即表示成功：

```text
Finished restoring checkpoint ... from .../pi05_libero/params.
Loaded norm stats from .../pi05_libero/assets/physical-intelligence/libero
Creating server ...
server listening on 0.0.0.0:8000
```

- WebSocket 监听 **8000** 端口；该终端需保持运行
- `Unable to initialize backend 'rocm'/'tpu'` 可忽略（本机用 CUDA）
- 若提示 `Norm stats not found in .../assets/pi05_libero/... , skipping` 后仍从 checkpoint 的 `assets/` 加载成功，也正常

下一步：另开终端跑 LIBERO 客户端连 `localhost:8000` 做评测（见 `examples/libero/README.md`）。

### 微调示例（需足够显存）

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
| `third_party/libero` | LIBERO 仿真源码（评测环境） |
| `third_party/lerobot` | 本机放置的 LeRobot 源码（避免 uv 拉 GitHub） |
| `examples/libero/` | LIBERO 评测示例与独立 venv |
| `~/.cache/openpi` | 默认 checkpoint / 资源缓存（可用 `OPENPI_DATA_HOME` 覆盖） |
| `/data/ubuntu/stephen/02-weight/checkpoints/jetson-pi-pi05/pi05_libero` | 本机可用的 pi05_libero 推理权重 |
| `/data/ubuntu/stephen/03-dataset/libero` | 本机已有的 LeRobot 格式 LIBERO 训练数据（约 33GB） |

更多权重说明见 `learning/pi05_libero.md`。
