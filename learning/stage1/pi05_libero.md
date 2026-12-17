# pi05_libero 预训练权重说明

## 是什么

`pi05_libero` 是 Physical Intelligence 发布的 **π₀.₅（pi05）在 LIBERO 上微调后的专家权重**，用途是：**直接在 LIBERO 仿真基准上做推理/评测**，不是通用底座。

| 项 | 内容 |
|---|---|
| 全称含义 | `pi05` = π₀.₅ 模型；`libero` = 在 LIBERO 数据上微调 |
| 远程路径 | `gs://openpi-assets/checkpoints/pi05_libero` |
| 本机缓存 | `~/.cache/openpi/openpi-assets/checkpoints/pi05_libero` |
| 定位 | **Inference 用**（官方表里标的是 Inference，不是纯 Fine-Tuning base） |
| 默认入口 | `uv run scripts/serve_policy.py --env LIBERO` 就会加载它 |

---

## 和 `pi05_base` 的关系

训练链路是两阶段：

1. **`pi05_base`**：在 10k+ 小时机器人数据上预训练的 π₀.₅ 底座（knowledge insulation，更好的开放场景泛化；本仓库训练/推理目前主要是 **flow matching head**）。
2. **`pi05_libero`**：以 `pi05_base` 为初始化，在 LIBERO 的 LeRobot 数据上再微调得到。

配置要点（`src/openpi/training/config.py` 中 `pi05_libero` TrainConfig）：

- 初始化权重：`gs://openpi-assets/checkpoints/pi05_base/params`
- 数据：`repo_id="physical-intelligence/libero"`
- 训练步数：**30,000**
- 模型：`Pi0Config(pi05=True, action_horizon=10, ...)`
- batch 256，peak lr `5e-5`，带 EMA

因此：下载到的 `pi05_libero` 是 **已经在 LIBERO 上微调完的成品**；若要从头复现微调，才需要再下 `pi05_base` 并跑 `train.py pi05_libero`。

---

## 它会干什么

面向 **Franka/Panda + LIBERO 桌面操作**，输入大致是：

- 第三人称相机图 + 腕部相机图
- 本体状态（8 维）
- 语言指令（prompt / task）

输出：

- **7 维动作**（前 6 维为 delta 关节相关，夹爪绝对），一次预测 **action_horizon=10** 步的动作块

评测套件与官方成绩（π0.5 @ 30k finetuned，见 `examples/libero/README.md`）：

| Suite | 成功率 |
|---|---|
| Libero Spatial | 98.8% |
| Libero Object | 98.2% |
| Libero Goal | 98.0% |
| Libero 10 | 92.4% |
| **Average** | **96.85%** |

---

## checkpoint 目录里通常有什么

下载时常见内容：

- `params/`：模型参数（JAX/orbax 风格）
- `assets/.../norm_stats.json`：该数据分布上的归一化统计（推理时要和训练一致）

没有这些，策略服务无法正确 restore。

首次运行例如：

```bash
uv run scripts/serve_policy.py --env LIBERO
```

会从 `gs://openpi-assets/checkpoints/pi05_libero` 下载到 `~/.cache/openpi/openpi-assets/checkpoints/pi05_libero`。

---

## 怎么用

默认（`--env LIBERO`）：

```bash
uv run scripts/serve_policy.py --env LIBERO
```

等价于加载：

- config：`pi05_libero`
- dir：`gs://openpi-assets/checkpoints/pi05_libero`

然后由 LIBERO 客户端连 websocket，把观测送来，拿动作块回去执行。

若要用**自己微调**的权重：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=checkpoints/pi05_libero/<exp>/<step>
```

相关训练命令示例：

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite
```

---

## 使用边界

- **强绑定 LIBERO 设定**（相机、state/action 定义、语言任务）。换真机或其它仿真，不能指望开箱即用。
- 和本机 `/data/ubuntu/stephen/03-dataset/libero` 是同一类任务数据的关系，但官方权重训练用的是 HF 上的 `physical-intelligence/libero`。
- 单卡 4090：**推理够用**；若再按同配置全量微调，显存压力大，通常要 LoRA/减 batch。

一句话：**`pi05_libero` = π₀.₅ 底座在 LIBERO 上微调 3 万步后的 SOTA 级评测权重，专门给 `--env LIBERO` 推理用。**

---

## `dataset/libero` vs `third_party/libero`

名字都带 libero，但是两样完全不同的东西；和 `pi05_libero` 权重的关系是「训练数据 / 评测环境」。

| | **dataset/libero** | **third_party/libero** |
|---|---|---|
| 本机路径 | `/data/ubuntu/stephen/03-dataset/libero`（约 33GB） | `openpi/third_party/libero`（LIBERO 源码） |
| 是什么 | **演示/示教轨迹数据**（LeRobot 格式） | **仿真评测 benchmark 代码**（MuJoCo / robosuite 等） |
| 干什么 | 给策略做 **微调训练**（模仿学习） | 在仿真里 **跑任务、算成功率** |
| 主要内容 | parquet 帧数据：双相机图、state(8)、action(7)、task；约 1693 episodes / 40 tasks | 环境、任务 BDDL、assets、benchmark 脚本；需 `pip install -e` |
| 和权重关系 | 同类数据用于训出/复现 `pi05_libero`（官方实际用的是 HF `physical-intelligence/libero`） | `serve_policy.py --env LIBERO` 起服务后，由这里的仿真客户端连上去评测 |
| 能否互相替代 | 否 | 否 |

流水线里怎么串起来：

```text
dataset/libero（或 HF physical-intelligence/libero）
        │
        ▼  微调训练（可选，官方已提供成品）
   pi05_base ──► pi05_libero 权重
        │
        ▼  推理服务
   serve_policy.py --env LIBERO
        │
        ▼  评测
   third_party/libero + examples/libero 客户端
```

简记：

- **dataset/libero** → 用来 **学** 策略  
- **third_party/libero** → 用来 **考** 策略  
- **pi05_libero** → 已经学好、拿去考的那份权重  

---

## LIBERO 各类任务说明（Spatial / Object / Goal / Libero 10）

这几类是 LIBERO 按「要迁移哪类知识」拆开的任务套件；`pi05_libero` 表里的成功率就是在各套件上的成绩。任务名定义见 `third_party/libero/libero/libero/benchmark/libero_suite_task_map.py`。

### 总览

| Suite | 测什么 | 典型变化 | 任务数 | pi05 成绩 |
|---|---|---|---|---|
| **Spatial** | 空间关系 | 物体/目标位置变，操作对象与目标大体不变 | 10 | 98.8% |
| **Object** | 物体识别 | 要抓的东西变，动作模式相近 | 10 | 98.2% |
| **Goal** | 目标/技能 | 场景相近，语言目标与动作类型变 | 10 | 98.0% |
| **Libero 10** | 综合长程 | 多物体、多步骤、场景更杂 | 10 | 92.4% |

前三类是「控制变量」式分布偏移；**Libero 10** 来自 **LIBERO-100** 里较难的 10 个（另有 **LIBERO-90** 常作预训练），知识缠在一起，所以平均分会被它拉低。整体平均约 **96.85%**。

### 举例

**1. Libero Spatial（空间）**  
同一类操作：「拿黑碗 → 放到盘子上」，但碗的位置一直在变，例如：

- 盘子和烤盅**之间**的黑碗  
- 烤盅**旁边**的黑碗  
- 桌面**中央**的黑碗  
- 灶台上 / 柜子上 / 抽屉里的黑碗  

重点：听懂 *between / next to / on* 这类空间描述，并在新布局里仍抓对。

**2. Libero Object（物体）**  
动作模式类似：「捡起来 → 放进篮子」，但对象在换，例如：

- alphabet soup / cream cheese / ketchup / milk / orange juice …  

重点：看清是哪一种包装，别抓错物。

**3. Libero Goal（目标）**  
场景差不多，但要做的事不同，例如：

- 打开柜子中层抽屉  
- 把碗放到灶上 / 盘子上 / 柜顶  
- 打开灶火  
- 把酒放到酒架上  
- 把盘子推到灶前  

重点：跟住语言目标，切换不同技能（开抽屉、推、放、开灶等）。

**4. Libero 10（综合长程）**  
多步、多物，例如：

- 把 alphabet soup **和** tomato sauce **都**放进篮子  
- 打开灶，并把摩卡壶放上去  
- 白杯子放左盘、黄白杯子放右盘  
- 黄白杯子放进微波炉并关上门  

重点：长指令、多物体协调，比前三类更难，所以成功率（92.4%）明显低一截。

一句话：**Spatial 考「在哪」，Object 考「是什么」，Goal 考「干什么」，Libero 10 考「一连串复杂事」。**

---

## 为什么 checkpoint 里要有 `norm_stats.json`

一句话：**模型学的不是原始关节角/动作数值，而是「按训练数据标定过的标准化数值」；推理时必须用同一套标定表，才能把输入/输出还原对。**

路径示例：`assets/physical-intelligence/libero/norm_stats.json`。官方说明见 `docs/norm_stats.md`；实现见 `src/openpi/shared/normalize.py`、`src/openpi/transforms.py`（`Normalize` / `Unnormalize`）、`src/openpi/policies/policy_config.py`。

### 1. 源头问题：原始量纲差太大

机器人里的 `state` / `action` 各维量纲和数值范围差很多，例如：

- 有的关节常在 \(\pm 0.1\) 附近抖  
- 有的在 \(2\sim 3\) 弧度  
- 夹爪在 \([0,1]\) 或 \([-1,1]\)  

若不做归一化，网络会更「在意」数值大的维度，梯度尺度也不稳。常见做法是：在**整份训练数据**上先统计每维分布，再映射到大致同量级（z-score 或分位数映射）。

openpi 存的就是这份统计。例如本机 `pi05_libero` 的 json 里有：

- `state`: mean / std / q01 / q99（8 维）  
- `actions`: mean / std / q01 / q99（7 维）  

来源：`scripts/compute_norm_stats.py` 扫训练数据 → 写出 `norm_stats.json`，训练时再和权重一起放进 checkpoint 的 `assets/`。

### 2. 训练时发生了什么

数据进模型前（z-score 示意）：

\[
x_{\text{norm}} = \frac{x - \mu}{\sigma+\varepsilon}
\]

或用分位数版映射到约 \([-1,1]\)。监督目标（动作）也按同一套 stats 归一化后再算 loss。  
因此 **网络权重记住的是「归一化空间」里的映射**，不是原始物理单位。

### 3. 推理时为什么必须带回同一份 stats

推理是训练的**逆过程对称**：

```text
真实观测 state（原始单位）
        │  Normalize(norm_stats)   ← 必须和训练时同一份
        ▼
   模型内部（归一化空间）
        │  Unnormalize(norm_stats) ← 同一份再反变换
        ▼
机器人可执行的真实动作
```

`policy_config.py` 里输入侧挂 `Normalize`，输出侧挂 `Unnormalize`，并且**刻意从 checkpoint 的 `assets/` 读取**（而不是随便用别处的 stats），以保证与原训练过程一致。

若换一套 mean/std：

- 同一姿态会被当成另一个归一化值 → 模型「看错」  
- 模型输出反变换错 → 动作幅度/方向全歪  

权重再好也没用。

### 4. 为什么不写进神经网络参数里？

归一化是**数据预处理契约**，不是某一层可学习权重：

| | 神经网络 `params/` | `norm_stats.json` |
|---|---|---|
| 学什么 | 视觉+语言→动作的函数 | 训练集上的 \(\mu,\sigma,q_{01},q_{99}\) |
| 怎么来 | 梯度下降 | 对数据做一遍统计（可离线） |
| 推理依赖 | 要 | **同样要**，且必须配对 |

它体积很小，但和权重强绑定，所以官方打包在 checkpoint 旁。

### 5. 和「换机器人 / 换数据集」的关系

- **同分布推理**（LIBERO 评测）：用 checkpoint 自带 stats。  
- **换数据微调**：要么重算新 stats，要么（若动作空间定义接近）复用某套预训练 robot 的 stats（见 `docs/norm_stats.md`）。选错会伤性能。

### 原理收束

1. 原始 state/action 尺度不一 → 必须归一化才好训。  
2. 归一化参数由**训练数据分布**决定，不是模型自己「学」进权重的。  
3. 模型只在归一化空间里工作 → 部署时输入要同样 Normalize，输出要同样 Unnormalize。  
4. 因此 checkpoint = **`params`（函数）+ `norm_stats`（坐标系标定）**；缺标定等于拿错坐标系做预测。
