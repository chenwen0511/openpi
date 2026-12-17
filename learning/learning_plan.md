以 **Physical Intelligence 的 `openpi**` 仓库作为进阶学习 Vision-Language-Action（VLA）模型的切入点非常扎实。该工程围绕 $\pi_0$、$\pi_{0\text{-FAST}}$ 和 $\pi_{0.5}$ 三类架构构建，同时覆盖了 JAX/Flax 与 PyTorch 双后端、LeRobot/RLDS 数据管线以及本地/远程策略服务部署，是一份兼具前沿算法设计与工程闭环的参考代码库。

下面为你整理一套从**工程跑通 → 架构拆解 → 数据与微调 → 推理部署 → 仿真环境搭建**的五阶段进阶学习计划。

---

### 一、 阶段划分与学习路线

| 阶段 | 核心目标 | 重点阅读与实践模块 | 检验标准 |
| --- | --- | --- | --- |
| **1. 跑通闭环** | 熟悉环境依赖、配置注册表与端到端推理链路 | `uv` 环境与子模块初始化、`src/openpi/training/config.py`、`src/openpi/policies/policy_config.py`、无机器人推理测试脚本 | 独立完成环境搭建，跑通随机输入推理与 LIBERO 基准推理 |
| **2. 拆解架构** | 理解多模态输入融合、Flow Matching 动作生成与离散动作分词差异 | `src/openpi/models/model.py`、`pi0.py`、`pi0_fast.py`、`pi0_config.py` 及 `models_pytorch/` 对应实现 | 讲清图像/本体状态/语言 token 组织方式，以及 $\pi_0$、$\pi_{0\text{-FAST}}$、$\pi_{0.5}$ 的核心差异 |
| **3. 数据与微调** | 掌握数据集转换、归一化统计与全量/LoRA/FSDP 微调 | `examples/libero/convert_libero_data_to_lerobot.py`、`scripts/compute_norm_stats.py`、`scripts/train.py` / `train_pytorch.py` | 完成自定义或 LIBERO 数据的微调训练，并在评估中看到任务成功率提升 |
| **4. 部署与扩展** | 掌握 C/S 远程推理架构、显存/延迟优化与新硬件接入 | `scripts/serve_policy.py`、`packages/openpi-client`、`src/openpi/policies/` 中的 `*Inputs` / `*Outputs` 变换 | 跑通远程 Policy Server 推理，并为目标机械臂编写输入输出映射 |
| **5. 仿真环境** | 学会从零理解并搭建 MuJoCo 系仿真评测环境 | MuJoCo / robosuite 基础、`third_party/libero`、`examples/libero/`、`examples/aloha_sim/`、无头 EGL/渲染 | 能独立装好依赖、解释「策略 ↔ 仿真」数据流，并手写/改通一个最小仿真步进循环 |

---

### 二、 分阶段详细执行建议

#### 第一阶段：环境配置与系统全景扫描

1. **完整拉取与依赖安装**：克隆仓库时务必带上 `--recurse-submodules` 更新子模块，并使用 `uv` 管理依赖。重点关注显卡显存门槛（推理通常需大于 8GB VRAM，LoRA 微调约大于 22.5GB，全量微调通常需要更高显存，如大于 70GB）。
2. **抓住主线配置中枢**：先看 `src/openpi/training/config.py` 中的 `TrainConfig` 注册机制，弄清模型配置、数据工厂、优化器与平台变换是如何串联起来的。
3. **跑通无硬件推理**：先运行仓库自带的无机器人推理测试脚本，验证权重自动下载与缓存（默认缓存在 `~/.cache/openpi/`）是否正常。

#### 第二阶段：深度拆解 VLA 模型家族

建议结合论文脉络与源码对照阅读，重点对比三类模型的设计取舍：

* **视觉-语言底座与多模态输入**：查看 `Observation` 的组织形式（多视角 RGB 图像、语言指令 token、本体状态如关节位置/速度/夹爪状态）以及 PaliGemma 视觉-语言骨干网络如何编码观测。
* **$\pi_0$ 与 $\pi_{0.5}$（Flow Matching 动作专家）**：理解流匹配（Flow Matching）相比传统离散扩散采样在连续控制平滑性与推理步数上的优势，以及动作块（action chunk）预测与分块执行机制。对比 $\pi_{0.5}$ 在状态表示、时间步条件注入（如自适应归一化相关设计）及泛化训练上的改进。
* **$\pi_{0\text{-FAST}}$（自回归 + FAST Tokenizer）**：对比连续流匹配头与基于 FAST 动作分词器的自回归预测路径，思考两者在动作精度、推理延迟与多任务扩展上的权衡。
* **JAX 与 PyTorch 双实现对照**：对照 `src/openpi/models/` 与 `src/openpi/models_pytorch/`，观察算子与注意力掩码/KV 缓存细节在双框架下的对齐方式。

#### 第三阶段：数据管线与微调实验

1. **数据格式与归一化统计**：以 `examples/libero/convert_libero_data_to_lerobot.py` 为蓝本，理解如何将轨迹数据转换为 LeRobot 格式（仓库亦支持 RLDS 等数据加载路径）。训练前务必运行 `scripts/compute_norm_stats.py` 计算动作与状态归一化统计量，并留意预训练统计量复用场景的说明。
2. **微调策略对比**：从 LIBERO 等标准基准入手，对比全量微调与 LoRA 微调在显存占用、收敛速度与过拟合风险上的表现；多卡场景下结合 FSDP/DDP 与混合精度设置观察吞吐量。

#### 第四阶段：策略服务与新本体适配

1. **解耦控制与算力**：研究 `scripts/serve_policy.py` 与 `packages/openpi-client` 的通信协议，理解为何在机器人控制中常将高算力 GPU 推理放在服务端，通过轻量客户端与机器人控制循环交互。
2. **接入自定义机械臂**：模仿现有平台（如 LIBERO、DROID、UR5、ALOHA 等）的 `*Inputs` 与 `*Outputs` 变换类，完成相机视角对齐、状态/动作维度映射以及动作空间转换。新仿真环境的系统搭建放到阶段 5。

#### 第五阶段：MuJoCo 仿真环境搭建

本仓评测侧并不「自研」一整套物理引擎，而是站在 **MuJoCo + 上层任务库** 上：

| 示例 | 物理 / 渲染 | 任务封装 | 入口 |
| --- | --- | --- | --- |
| LIBERO | MuJoCo `3.2.3` + robosuite `1.4.1` | `third_party/libero` | `examples/libero/main.py` + `requirements.txt` |
| ALOHA Sim | MuJoCo（见 `examples/aloha_sim/requirements.txt`） | ALOHA 仿真封装 | `examples/aloha_sim/` |

建议按下面顺序学「如何搭仿真」，而不是只会敲评测命令：

1. **分清三层**：MuJoCo（物理与渲染）→ robosuite / 场景资产（机器人、桌子、物体、相机）→ LIBERO / 任务脚本（语言指令、成功判定、reset）。openpi 的 `examples/libero` 只是最外层：拉观测 → 调 Policy Server → `env.step`。
2. **独立装通依赖**：对照 `examples/libero/requirements.txt` 弄清 `mujoco`、`robosuite` 与 libero 子模块的关系；无显示器机器重点搞清 **EGL / OSMesa** 与 `MUJOCO_GL`（`aloha_sim/README.md` 也有 EGL 相关提示）。
3. **最小步进循环**：不接策略，先 `reset` → 读相机/状态 → 随机或零动作 `step` → 看 `done` / success；再接上 `websocket_client` 把动作换成模型输出。
4. **对照改环境**：以 `examples/libero/main.py` 与 `src/openpi/policies/libero_policy.py` 为模板，搞清图像键、state 维、action 维如何对齐；再尝试读 `examples/aloha_sim/`，对比另一套仿真接入方式。
5. **可选加深**：MuJoCo 官方文档中的 MJCF、执行器、相机与接触；robosuite 里 controller / robot / arena 如何拼成环境——为自定义仿真 Inputs/Outputs 打底。

检验标准：能画一张「观测从仿真相机出来 → 归一化/tokenize → 模型 → 动作回仿真」的数据流图，并说明 LIBERO 评测里哪些依赖属于 MuJoCo/robosuite、哪些属于 openpi。

---

### 三、 实用避坑提示

* **显存与批大小**：微调阶段注意 GPU 显存分配参数（如 JAX 侧的 `XLA_PYTHON_CLIENT_MEM_FRACTION`）与梯度/优化器状态占用，显存吃紧时优先从 LoRA、减小 batch size 或使用 PyTorch 对应训练脚本切入。
* **关注特性支持边界**：不同模型变体与 JAX / PyTorch 后端对微调方式、量化或导出工具的支持程度可能存在差异，实验前先核对对应配置的说明与脚本支持范围。
* **仿真渲染**：无头服务器上 MuJoCo 常见 EGL 报错；优先确认 `MUJOCO_GL`、GPU/驱动与系统 EGL 库，再排查 robosuite/LIBERO 资产路径。
---

### 四、当前进度对照（2026-12-17）

| 阶段 | 计划检验标准 | 当前状态 |
| --- | --- | --- |
| **1. 跑通闭环** | 环境搭建 + 随机/LIBERO 推理 | ✅ 基本完成：`uv` 环境、本地权重起服、`simple_client` 冒烟、LIBERO 各 suite 快速评测（多为 `num-trials-per-task 1`） |
| **2. 拆解架构** | 讲清多模态输入与 π₀ / FAST / π₀.₅ 差异 | ◐ 笔记已写 `stage2/model_arch.md`；建议对照 `pi0_pytorch.py` 再过一遍 |
| **3. 数据与微调** | 转数据 + norm_stats + 微调并看到成功率变化 | ⬜ 未开始；本机已有 `03-dataset/libero` 与 `pi05_base`，具备开训条件 |
| **4. 部署与扩展** | 远程 Policy Server + 自定义 Inputs/Outputs | ◐ 已跑通 C/S 推理与 LIBERO 客户端；尚未做新本体适配 |
| **5. 仿真环境** | 独立理解/搭建 MuJoCo 系仿真与最小步进循环 | ⬜ 未系统做；已能跑 LIBERO 评测，但尚未从 MuJoCo/robosuite 层拆清如何搭环境 |

已完成笔记：`episode.md`、`Lerobot.md`、`start_up.md`、`pi05_libero.md`、`inference_and_eval.md`、`stage2/model_arch.md`、`stage3/libero_datasets.md`。

**建议下一步（按计划顺序）：阶段 2 → 阶段 3 → 阶段 4 → 阶段 5（MuJoCo 仿真搭建）。**
