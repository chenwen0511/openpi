# 推理与评测（策略服务已起来之后）

前置：策略服务已在监听，例如：

```text
Loaded norm stats from .../pi05_libero/assets/physical-intelligence/libero
Creating server ...
server listening on 0.0.0.0:8000
```

本机推荐启动方式（用本地权重，免 GCS 下载）：

```bash
cd ~/stephen/01-code/openpi

uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=/data/ubuntu/stephen/02-weight/checkpoints/jetson-pi-pi05/pi05_libero
```

**保持该终端运行不要关。** 另开终端做客户端：仿真出观测 → 发给 `:8000` → 拿动作执行。

---

## 流程示意

```text
终端 A（已起）: serve_policy  ← 加载 pi05_libero，监听 :8000
终端 B（客户端）: LIBERO 仿真 → websocket 推理 → 执行动作 → 统计成功
```

---

## 1. 先冒烟（不跑仿真）

确认策略服务能推理：

```bash
cd ~/stephen/01-code/openpi
uv run examples/simple_client/main.py --env LIBERO
```

能持续打出推理结果/速率，说明服务端 OK。

---

## 2. 正式评测：LIBERO 仿真客户端

官方说明见 `examples/libero/README.md`。客户端默认连 `host/port = 0.0.0.0:8000`，默认 suite 为 `libero_spatial`，每任务 50 次 episode。

### 2.1 准备客户端环境

本机若已有 `examples/libero/.venv`，需确认其中已安装 `libero` 与 `openpi_client`。若还缺 `libero`：

```bash
cd ~/stephen/01-code/openpi
source examples/libero/.venv/bin/activate

uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero
```

若尚无 venv，可按官方：

```bash
uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate
# 再执行上面的 uv pip sync / install
```

### 2.2 跑评测

```bash
cd ~/stephen/01-code/openpi
source examples/libero/.venv/bin/activate
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero

# 默认 libero_spatial，连本机 8000
MUJOCO_GL=egl python examples/libero/main.py

# 若 egl 报错，改用：
# MUJOCO_GL=glx python examples/libero/main.py
```

### 2.3 常用参数

```bash
# 换任务套件
python examples/libero/main.py --args.task-suite-name libero_object
python examples/libero/main.py --args.task-suite-name libero_goal
python examples/libero/main.py --args.task-suite-name libero_10

# 先少跑几次做验证（默认 50 很久）
python examples/libero/main.py --args.num-trials-per-task 1

# 指定服务地址（本机一般不用改）
python examples/libero/main.py --args.host 127.0.0.1 --args.port 8000
```

可选 suite：`libero_spatial` / `libero_object` / `libero_goal` / `libero_10` / `libero_90`。

视频默认写到 `data/libero/videos/`，终端里会打印成功率。

---

## 3. Docker 方式（可选）

```bash
sudo xhost +local:docker

# 默认 checkpoint + 默认 task suite
SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build

# 自定义本地 checkpoint / suite 示例
export SERVER_ARGS="--env LIBERO policy:checkpoint --policy.config pi05_libero --policy.dir ./my_custom_checkpoint"
export CLIENT_ARGS="--args.task-suite-name libero_10"
```

`egl` 有问题时可加：`MUJOCO_GL=glx`。

---

## 4. 注意

1. 不要再开第二个 `serve_policy` 占 8000；以当前占用 8000 的进程为准。  
2. 完整 4 个 suite × 每任务 50 episode 很耗时；先 `--args.num-trials-per-task 1` 验证通。  
3. 服务端日志里 `rocm` / `tpu` 警告可忽略（本机用 CUDA）。  
4. 官方 `pi05_libero` 参考成绩见 `examples/libero/README.md`（平均约 96.85%）；任务套件含义见 `learning/pi05_libero.md`。

---

## 5. 相关路径

| 路径 | 说明 |
|------|------|
| `scripts/serve_policy.py` | 策略 WebSocket 服务 |
| `examples/libero/main.py` | LIBERO 评测客户端 |
| `examples/simple_client/main.py` | 无仿真冒烟客户端 |
| `examples/libero/.venv` | 客户端独立 Python 3.8 环境 |
| `third_party/libero` | LIBERO 仿真源码 |
| `/data/ubuntu/stephen/02-weight/checkpoints/jetson-pi-pi05/pi05_libero` | 本机推理权重 |
