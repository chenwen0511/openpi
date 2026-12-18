# Stage 3：π₀.₅ + LIBERO 微调 → 评测上线

目标：用本机 **LeRobot v2.1 LIBERO** 微调 **π₀.₅**，再起策略服务做仿真评测。

| 项 | 本机路径 / 配置名 |
|---|---|
| 训练数据（v2.1，已转好） | `/data/ubuntu/stephen/03-dataset/libero` |
| 旧数据备份（v3，不可直接训） | `/data/ubuntu/stephen/03-dataset/libero_v3` |
| RLDS 原始包 | `/data/ubuntu/stephen/03-dataset/modified_libero_rlds` |
| 初始化权重 | `/data/ubuntu/stephen/02-weight/pi05_base/params` |
| norm_stats | `assets/pi05_libero/libero/norm_stats.json` |
| 配置名 | `pi05_libero`（`src/openpi/training/config.py`） |
| 训练 / 评测 | `scripts/train.py` · `serve_policy.py` + `examples/libero/main.py` |

对照笔记：`libero_datasets.md`、`stage2/model_arch.md`、`stage1/inference_and_eval.md`。

---

## 1. 训练原理与 Loss

### 1.1 在学什么

π₀.₅ 在 LIBERO 上是 **行为克隆 + Flow Matching**：

- 输入：双相机图像 + 语言指令（task）+ 本体状态  
- 输出：未来 `action_horizon=10` 步的动作块（内部 pad 到 `action_dim=32`，LIBERO 真动作 7 维）  
- 初始化：`pi05_base`，再在 LIBERO 示教上微调  

π₀.₅ 相对 π₀：时间步更多走 **adaRMS** 注入 Action Expert；本配置里 `discrete_state_input=False`，state 仍按连续量处理（与「state 进语言」的完整 π₀.₅ 叙事略有开关差异，以 config 为准）。

### 1.2 Loss：Flow Matching MSE

源码：`src/openpi/models/pi0.py` → `compute_loss`（PyTorch 对应 `PI0Pytorch.forward`）。

#### 一张图看懂（横轴 \(t\)，纵轴动作空间）

把动作块压成「一维示意」：横轴是 flow 时间 \(t\)，纵轴是当前位置 \(x\)。

```text
  动作空间 x
       ▲
   ε   │                         ●  噪声 ε          t = 1（纯噪声）
       │                       ／
       │                     ／
       │                   ／   ← 直线：x_t = (1-t)·a + t·ε
       │                 ／        速度方向恒定：u_t = ε − a（箭头↗）
       │               ●───── 训练采样点 (x_t, t)：学 v_t ≈ u_t
       │             ／
       │           ／
   a   │         ●  真动作 a                    t = 0（干净动作）
       │
       └─────────┼─────────────────────────────▶  t
                 0              0.5              1

  训练：随机抽 t，在线上取 x_t，让网络预测速度 v_t，loss = MSE(v_t, u_t)
  推理：从右侧 t=1 的噪声出发，沿 −u 方向欧拉积分走到左侧 t=0 → 得到动作块
```

```mermaid
xychart-beta
    title "Flow Matching 路径：x_t 随 t（示意一维）"
    x-axis "t : 0=动作 a → 1=噪声 ε" [0, 0.25, 0.5, 0.75, 1]
    y-axis "动作空间 x（示意）" 0 --> 10
    line "x_t = (1-t)a + tε" [2, 4, 6, 8, 10]
```

| 符号 | 含义 | 图上位置 |
|------|------|----------|
| \(a\) | 示教真动作 | 左端点 \(t=0\) |
| \(\varepsilon\) | 高斯噪声 | 右端点 \(t=1\) |
| \(x_t\) | 插值状态 | 直线上任意一点 |
| \(u_t=\varepsilon-a\) | 目标速度（常数向量） | 沿直线指向噪声的方向 |
| \(v_t\) | 网络预测速度 | 应对齐 \(u_t\) |
| loss | \(\mathrm{MSE}(v_t,u_t)\) | 速度箭头差的平方 |

对 batch 里每条轨迹的动作块 \(a\)：

1. 采噪声 \(\varepsilon \sim \mathcal{N}(0,I)\)，时间 \(t \sim \mathrm{Beta}(1.5,1)\) 再缩放到 \((0.001,1)\)  
2. 线性插值到噪声侧：  
   \[
   x_t = t\,\varepsilon + (1-t)\,a
   \]
3. 目标速度场：  
   \[
   u_t = \varepsilon - a
   \]
4. 网络吃 **prefix**（图+语言）和 **suffix**（\(x_t\), \(t\)），预测 \(v_t\)  
5. **逐维 MSE，再对动作维求平均**（保留 batch 与 horizon）：

```python
# pi0.py（节选）
x_t = time_expanded * noise + (1 - time_expanded) * actions
u_t = noise - actions
# ... embed_prefix / embed_suffix → PaliGemma+Expert ...
v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
return jnp.mean(jnp.square(v_t - u_t), axis=-1)  # shape [*b, ah]
```

训练步里再对返回的 loss **mean** 成标量后反传（见 `scripts/train.py` 的 `train_step`）。

直觉：模型学的是「从噪声走到真动作」的速度场；推理时从 \(t=1\) 欧拉积分到 \(t=0\) 得到动作块（`sample_actions`）。

**一句话抓住训练核心：**

> 在随机采样点 \((x_t, t)\) 上，学 \(v_t \approx u_t\)。

这就是优化目标本身。稍补条件：\(v_t\) 不只看 \(x_t,t\)，还条件在 **当前观测**（图 + 语言 + state）上——学的是「在这种场景下，从噪声往真动作走该有多快、往哪走」；推理时再从 \(t=1\) 积到 \(t=0\) 得到动作块。

### 1.3 数据进模型的链路

```text
openvla/modified_libero_rlds (TFRecord)
  → convert_libero_data_to_lerobot.py
  → LeRobot v2.1：image / wrist_image / state / actions + tasks.jsonl
  → RepackTransform
  → LiberoInputs → Observation
  → Normalize(norm_stats)
  → tokenize / pad
  → compute_loss
```

| 转换后字段 | Repack 后 | 给模型 |
|---|---|---|
| `image` | `observation/image` | `base_0_rgb` |
| `wrist_image` | `observation/wrist_image` | `left_wrist_0_rgb` |
| `state` | `observation/state` | `state` |
| `actions` | `actions` | pad 到 `action_dim` |

语言：`prompt_from_task=True` → `meta/tasks.jsonl` + `task_index` → `prompt`。

---

## 2. 本机已完成：配置修改

文件：`src/openpi/training/config.py`（直接改 `pi05_libero`，未另起 local 名）。

### 2.1 `TrainConfig(name="pi05_libero")`

| 项 | 官方默认 | 本机已改 |
|---|---|---|
| `repo_id` | `physical-intelligence/libero` | `"libero"`（配合 `HF_LEROBOT_HOME=.../03-dataset`） |
| `batch_size` | `256` | `8`（4090） |
| `weight_loader` | `gs://.../pi05_base/params` | `/data/ubuntu/stephen/02-weight/pi05_base/params` |
| `extra_delta_transform` | `False` | 保持 `False` |
| 模型 | `Pi0Config(pi05=True, action_horizon=10, ...)` | 未改 |

对应片段：

```python
TrainConfig(
    name="pi05_libero",
    model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
    data=LeRobotLiberoDataConfig(
        repo_id="libero",
        base_config=DataConfig(prompt_from_task=True),
        extra_delta_transform=False,
    ),
    batch_size=8,
    weight_loader=weight_loaders.CheckpointWeightLoader(
        "/data/ubuntu/stephen/02-weight/pi05_base/params"
    ),
    num_train_steps=30_000,
    ...
)
```

### 2.2 `LeRobotLiberoDataConfig` 的 Repack

转换脚本产出官方字段后，Repack 用默认映射（**必须包在 `Group(inputs=[...])` 里**）：

```python
repack_transform = _transforms.Group(
    inputs=[
        _transforms.RepackTransform(
            {
                "observation/image": "image",
                "observation/wrist_image": "wrist_image",
                "observation/state": "state",
                "actions": "actions",
                "prompt": "prompt",
            }
        )
    ]
)
```

`action_sequence_keys` 保持默认 `("actions",)`（与转换后的列名一致）。

### 2.3 环境变量（每次开训 / 算 stats 都要）

```bash
export HF_LEROBOT_HOME=/data/ubuntu/stephen/03-dataset
```

---

## 3. 本机已完成：数据处理过程

### 3.1 为什么要转数据

| | 旧 `libero`（现 `libero_v3`） | 新 `libero`（训练用） |
|---|---|---|
| 格式 | LeRobot **v3.0** | LeRobot **v2.1** |
| meta | `tasks.parquet` / `episodes/*.parquet` | `tasks.jsonl` / `episodes.jsonl` / `episodes_stats.jsonl` |
| 字段 | `observation.images.image`、`action` 等 | `image`、`wrist_image`、`actions` |
| 与本仓 | `third_party/lerobot` 要 `tasks.jsonl` → **读失败** | 可直接 `LeRobotDatasetMetadata("libero")` |

踩坑：v3 缺 `tasks.jsonl` 时，LeRobot 会回退去 HuggingFace 拉数据；离线则变成 `Network is unreachable`。

### 3.2 步骤一：下载 RLDS

```bash
export HF_ENDPOINT=https://hf-mirror.com   # 直连 huggingface.co 不通时用
cd ~/stephen/01-code/openpi
uv run huggingface-cli download openvla/modified_libero_rlds \
  --repo-type dataset \
  --local-dir /data/ubuntu/stephen/03-dataset/modified_libero_rlds
```

得到四个 suite 目录：`libero_10/goal/object/spatial_no_noops`（约 **9.6G**）。

### 3.3 步骤二：挪开旧 v3

转换脚本会 `rmtree($HF_LEROBOT_HOME/libero)`，先备份：

```bash
mv /data/ubuntu/stephen/03-dataset/libero \
   /data/ubuntu/stephen/03-dataset/libero_v3
```

### 3.4 步骤三：RLDS → LeRobot v2.1

脚本：`examples/libero/convert_libero_data_to_lerobot.py`（`REPO_NAME = "libero"`）。

依赖注意（本机踩过）：

- 需 `tensorflow` + `tensorflow_datasets`
- **`uv run` 可能把 `protobuf` 降回去**导致 `tfds.load` 挂掉  
- 本机可用组合示例：`tensorflow==2.18` + `protobuf==6.31.1`，并用 **`.venv/bin/python` 直接跑**，避免 sync 回退：

```bash
export HF_LEROBOT_HOME=/data/ubuntu/stephen/03-dataset
cd ~/stephen/01-code/openpi
# 按需：uv pip install 'tensorflow==2.18.0' 'tensorflow-datasets==4.9.7' 'protobuf==6.31.1'
.venv/bin/python examples/libero/convert_libero_data_to_lerobot.py \
  --data_dir /data/ubuntu/stephen/03-dataset/modified_libero_rlds
```

**结果（已完成）：**

| 项 | 值 |
|---|---|
| 路径 | `/data/ubuntu/stephen/03-dataset/libero` |
| `codebase_version` | `v2.1` |
| episodes / frames / tasks | 1693 / 273465 / 40 |
| 体积 | 约 33G |
| 特征 | `image`, `wrist_image`, `state`, `actions`, … |

验收：目录下有 `meta/tasks.jsonl`、`meta/episodes.jsonl`；`LeRobotDatasetMetadata("libero")` 能加载。

### 3.5 步骤四：compute_norm_stats

```bash
export HF_LEROBOT_HOME=/data/ubuntu/stephen/03-dataset
cd ~/stephen/01-code/openpi
.venv/bin/python scripts/compute_norm_stats.py --config-name pi05_libero
# 或：uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

**已写出：** `assets/pi05_libero/libero/norm_stats.json`（约 3 万+ batches，二十来分钟量级）。

---

## 4. 训练脚本

### 4.1 JAX（推荐：LoRA，4090 可用）

全量 `pi05_libero` 在 24GB 上初始化即 OOM（还占一份 EMA）。本机已加配置 **`pi05_libero_low_mem_finetune`**：

- `gemma_2b_lora` + `gemma_300m_lora`
- `ema_decay=None`，`batch_size=1`（4090 上 batch=2 仍可能 OOM）
- 同一套 `repo_id=libero` / 本机 `pi05_base`

```bash
export HF_LEROBOT_HOME=/data/ubuntu/stephen/03-dataset
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

# 开训前尽量清掉占显存的其它进程（nvidia-smi 里 sam3/pose 等曾占 ~8GB）
uv run scripts/train.py pi05_libero_low_mem_finetune \
  --exp-name=libero_local_pi05_lora \
  --overwrite
```

仍 OOM：先 `nvidia-smi` 清掉占卡进程；可再试 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`。  
checkpoint：`checkpoints/pi05_libero_low_mem_finetune/<exp-name>/<step>/`

全量微调（`pi05_libero`）官方门槛约 **>70GB**，单卡 4090 不建议。

### 4.2 读懂一次 LoRA 启动日志（本机实录）

下面按时间顺序拆开 `pi05_libero_low_mem_finetune` 启动日志（你贴的那段；形状显示当时 **batch=2**）。帮助对照「数据 → 权重 → 可训参数 → 第一步算子」在项目里分别是什么。

#### A. DataLoader 已就绪：`Initialized data loader`

```text
[0].images['base_0_rgb']: (2, 224, 224, 3)@float32
[0].images['left_wrist_0_rgb']: (2, 224, 224, 3)@float32
[0].images['right_wrist_0_rgb']: (2, 224, 224, 3)@float32
[0].image_masks[...]: (2,)@bool
[0].state: (2, 32)@float32
[0].tokenized_prompt: (2, 200)@int32
[0].tokenized_prompt_mask: (2, 200)@bool
[1]: (2, 10, 32)@float32
```

| 字段 | 形状含义 | 对应项目概念 |
|------|----------|--------------|
| 第一维 `2` | **batch_size** | 配置 / CLI 的 batch；改成 1 时这里应变成 `(1, …)` |
| 三路 `images` 224² | SigLIP/PaliGemma 输入 | LIBERO 第三人称 + 左腕；右腕常为零图 |
| `image_masks` | 该视角是否有效 | π₀.₅ 对 pad 图可 mask |
| `state (…, 32)` | 本体状态 pad 到 `action_dim` | 原始 8 维 → pad 到 32 |
| `tokenized_prompt (…, 200)` | 语言 token | π₀.₅ `max_token_len=200` |
| `[1] (…, 10, 32)` | **动作块** `Actions` | `action_horizon=10`，最后一维 pad 到 32（真动作 7 维） |

`[0]` = `Observation` 树，`[1]` = `actions`。说明 **Repack → LiberoInputs → Normalize → tokenize/pad** 整条数据链已通。

#### B. 加载底座：`Restoring checkpoint from .../pi05_base/params`

```text
/jax/checkpoint/read/bytes_per_sec: 3.9 GiB/s (total bytes: 12.5 GiB)
Finished restoring checkpoint in 3.24 seconds
```

- Orbax 从本机 `pi05_base` 读入约 **12.5GB** 参数（磁盘上的 checkpoint 体积感）。  
- 这是 **预训练全量权重**；LoRA 会在其上再挂可训练的低秩旁路。  
- 读盘很快（数秒）≠ 后面训练不吃显存：权重进 GPU 后还有激活、梯度、优化器状态。

#### C. 训练状态树：`Initialized train state`

日志里打印的是 `train_state.params` 的叶子形状，可分成三块理解：

**1）视觉骨干 `PaliGemma.img`（SigLIP）**

- `embedding`：14×14 patch、3→1152  
- `Transformer/encoderblock`：27 层视觉 Transformer  
- 一般随底座加载；LoRA 配置主要动的是后面的 LLM/专家侧

**2）语言 + 动作专家 `PaliGemma.llm`（LoRA 的核心）**

注意同时出现「大权重 `w` / `gating_einsum`」和「`lora_a` / `lora_b`」：

```text
.../attn/.../q_einsum/w          (18, 8, 2048, 256)@bfloat16   ← 冻结的底座
.../attn/.../q_einsum/lora_a     (18, 8, 2048, 16)@float32     ← 可训
.../attn/.../q_einsum/lora_b     (18, 8, 16, 256)@float32      ← 可训
.../mlp/gating_einsum_lora_a/b   ...
.../mlp_1/..._lora_a/b           ...   ← action expert 一侧（宽度 1024）
```

| 现象 | 含义 |
|------|------|
| `*_1` / 宽度 1024 | **Action Expert**（与 2048 宽的 VLM 主干并列） |
| `lora_a` / `lora_b` | 低秩适配器；`freeze_filter` 冻住非 lora，只训这些 |
| 底座多为 `@bfloat16`，lora 多为 `@float32` | 省显存存底座，适配器用更高精度更新 |
| `18` 层 | Gemma 堆叠层数 |
| `embedder/input_embedding (257152, 2048)` | 词表很大，占显存大头之一 |
| `final_norm_1` / `pre_*_norm_1` 的 `Dense` | π₀.₅ **adaRMS** 相关（时间条件进 expert） |

**3）Flow Matching 头（始终在训的小模块）**

```text
action_in_proj   (32 → 1024)   噪声动作 → expert 宽度
action_out_proj  (1024 → 32)   expert → 速度场 v_t
time_mlp_in/out  (1024 ↔ 1024) π₀.₅ 时间嵌入 → adaRMS 条件
```

对应笔记 §1：网络预测 \(v_t\)，loss 对 \(u_t\)。

#### D. 进度条出现：`0%|...| 0/30000`

- `num_train_steps=30_000` 的 tqdm 已创建。  
- **此时仍可能卡在第一次 `train_step` 的 JIT 编译**（要构图、估显存），还没打出 `loss=`。

#### E. XLA 重物化警告（显存告急前兆）

```text
Can't reduce memory use below 9.95GiB by rematerialization;
only reduced to 16.30GiB, down from 16.51GiB
```

含义：编译器想用「少存激活、多算一遍」（rematerialization）压峰值，但峰值仍约 **16.3GiB 激活相关**，压不下去。  
4090 总共 24GiB；若还被其它进程占了数 GB，下一步分配再要 ~5–6GiB 就会炸。

#### F. 本机后续结果（同一次实验）

首步真正执行时出现：

```text
RESOURCE_EXHAUSTED: Out of memory while trying to allocate ~5.53GiB
ptrain_step(...)  ← 已进入训练步，但前向/反传峰值不够
```

结论对照：

| 阶段 | 本机状态 |
|------|----------|
| 数据管线 | ✅ batch 形状正确 |
| 底座 restore | ✅ |
| LoRA 参数挂上 | ✅ 日志里有大量 `lora_*` |
| 第一步 `train_step` | ❌ 峰值显存不够（batch=2 仍 OOM） |

**实务建议：** `nvidia-smi` 清掉无关占卡进程 → `batch_size=1`（或 CLI `--batch-size=1`）→ 再跑；看到周期性 `loss=` / 写出 `checkpoints/.../<step>` 才算真正跑稳。

### 4.3 PyTorch（可选）

```bash
uv run examples/convert_jax_model_to_pytorch.py \
  --config_name pi05_libero \
  --checkpoint_dir /data/ubuntu/stephen/02-weight/pi05_base \
  --output_path /data/ubuntu/stephen/02-weight/pi05_base_pytorch
# 配置 pytorch_weight_path 后：
uv run scripts/train_pytorch.py pi05_libero \
  --exp_name libero_local_pi05_pt --save_interval 1000
```

PyTorch 路径当前不支持 LoRA / FSDP / EMA / 混合精度（见仓库 README）。

---

## 5. 测评上线

训练完成后：**起 Policy Server → 冒烟 → LIBERO 仿真客户端**。

### 5.1 起服务

```bash
cd ~/stephen/01-code/openpi
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=checkpoints/pi05_libero/libero_local_pi05/20000
```

对照成品权重：`/data/ubuntu/stephen/02-weight/checkpoints/jetson-pi-pi05/pi05_libero`——上自己的权重时只换 `--policy.dir`。

### 5.2 冒烟 / 仿真评测

```bash
uv run examples/simple_client/main.py --env LIBERO
```

```bash
source examples/libero/.venv/bin/activate
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero
python examples/libero/main.py \
  --args.task-suite-name libero_spatial \
  --args.num-trials-per-task 10
```

官方 `@30k` 参考平均约 **96.85%**（见 `examples/libero/README.md`）。

### 5.3 检查清单

| 步骤 | 状态 / 标准 |
|---|---|
| 数据 v2.1 | ✅ `libero` + `tasks.jsonl` |
| 配置 | ✅ `repo_id` / Repack / 本机权重 / `batch_size=8` |
| norm_stats | ✅ `assets/pi05_libero/libero/norm_stats.json` |
| 训练 | ⬜ loss 下降并落盘 |
| 服务 + 评测 | ⬜ `:8000` + LIBERO 成功率 |

---

## 6. 一条龙（当前状态）

```bash
cd ~/stephen/01-code/openpi
export HF_LEROBOT_HOME=/data/ubuntu/stephen/03-dataset
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

# 数据与 norm_stats 已就绪；4090 用 LoRA：
uv run scripts/train.py pi05_libero_low_mem_finetune \
  --exp-name=libero_local_pi05_lora --overwrite

# 训完评测：
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero_low_mem_finetune \
  --policy.dir=checkpoints/pi05_libero_low_mem_finetune/libero_local_pi05_lora/30000
```

---

## 7. 常见坑（本机实踩）

- **LeRobot v3 不能直接训**：缺 `tasks.jsonl` → 回退 HF → 离线报 Network unreachable。要用 RLDS 转 v2.1。  
- **`uv run` 与 protobuf**：跑转换时可能把 `protobuf` 降回 4.x，导致 `tfds` 挂掉；用固定版本 + `.venv/bin/python`。  
- **`repo_id=="libero"` 笔误**：必须是单个 `=`。  
- **Repack 必须是 `Group`**：裸 `RepackTransform` 没有 `.inputs`，dataloader 会挂。  
- **相对路径权重** `pi05_base/params`：相对 cwd 找不到；用绝对路径。  
- **4090 + batch 256**：OOM；config 已改 `8`。  
- **转换会删 `$HF_LEROBOT_HOME/libero`**：先 `mv` 成 `libero_v3`。  
- **EGL**：无头评测见 `MUJOCO_GL` / `examples/libero/README.md`。

---

## 8. 建议阅读顺序

1. §1 Loss + Flow Matching 图  
2. §2 配置修改 + §3 数据处理（本机实操记录）  
3. §4 `train.py` → §5 评测上线
