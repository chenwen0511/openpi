以 **Physical Intelligence 的 `openpi**` 仓库作为进阶学习 Vision-Language-Action（VLA）模型的切入点非常扎实。该工程围绕 $\pi_0$、$\pi_{0\text{-FAST}}$ 和 $\pi_{0.5}$ 三类架构构建，同时覆盖了 JAX/Flax 与 PyTorch 双后端、LeRobot/RLDS 数据管线以及本地/远程策略服务部署，是一份兼具前沿算法设计与工程闭环的参考代码库。

下面为你整理一套从**工程跑通 → 架构拆解 → 数据与微调 → 推理部署与前沿扩展**的四阶段进阶学习计划。

---

### 一、 阶段划分与学习路线

| 阶段 | 核心目标 | 重点阅读与实践模块 | 检验标准 |
| --- | --- | --- | --- |
| **1. 跑通闭环** | 熟悉环境依赖、配置注册表与端到端推理链路 | `uv` 环境与子模块初始化、`src/openpi/training/config.py`、`src/openpi/policies/policy_config.py`、无机器人推理测试脚本 | 独立完成环境搭建，跑通随机输入推理与 LIBERO 基准推理 |
| **2. 拆解架构** | 理解多模态输入融合、Flow Matching 动作生成与离散动作分词差异 | `src/openpi/models/base_model.py`、`pi0.py`、`pi0_fast.py`、`pi05.py` 及 `models_pytorch/` 对应实现 | 讲清图像/本体状态/语言 token 组织方式，以及 $\pi_0$、$\pi_{0\text{-FAST}}$、$\pi_{0.5}$ 的核心差异 |
| **3. 数据与微调** | 掌握数据集转换、归一化统计与全量/LoRA/FSDP 微调 | `examples/libero/convert_libero_data_to_lerobot.py`、`scripts/compute_norm_stats.py`、`scripts/train.py` / `train_pytorch.py` | 完成自定义或 LIBERO 数据的微调训练，并在评估中看到任务成功率提升 |
| **4. 部署与扩展** | 掌握 C/S 远程推理架构、显存/延迟优化与新硬件接入 | `scripts/serve_policy.py`、`packages/openpi-client`、`src/openpi/policies/` 中的 `*Inputs` / `*Outputs` 变换 | 跑通远程 Policy Server 推理，并为目标机械臂或仿真环境编写输入输出映射 |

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
2. **接入自定义环境或机械臂**：模仿现有平台（如 LIBERO、DROID、UR5 等）的 `*Inputs` 与 `*Outputs` 变换类，完成相机视角对齐、状态/动作维度映射以及动作空间转换。

---

### 三、 实用避坑提示

* **显存与批大小**：微调阶段注意 GPU 显存分配参数（如 JAX 侧的 `XLA_PYTHON_CLIENT_MEM_FRACTION`）与梯度/优化器状态占用，显存吃紧时优先从 LoRA、减小 batch size 或使用 PyTorch 对应训练脚本切入。
* **关注特性支持边界**：不同模型变体与 JAX / PyTorch 后端对微调方式、量化或导出工具的支持程度可能存在差异，实验前先核对对应配置的说明与脚本支持范围。
---

### 四、当前进度对照（2026-12-17）

| 阶段 | 计划检验标准 | 当前状态 |
| --- | --- | --- |
| **1. 跑通闭环** | 环境搭建 + 随机/LIBERO 推理 | ✅ 基本完成：`uv` 环境、本地权重起服、`simple_client` 冒烟、LIBERO 各 suite 快速评测（多为 `num-trials-per-task 1`） |
| **2. 拆解架构** | 讲清多模态输入与 π₀ / FAST / π₀.₅ 差异 | ⬜ 未系统做；已具备外围概念（episode、norm_stats、套件），尚未深入 `pi0.py` / Flow Matching |
| **3. 数据与微调** | 转数据 + norm_stats + 微调并看到成功率变化 | ⬜ 未开始；本机已有 `03-dataset/libero` 与 `pi05_base`，具备开训条件 |
| **4. 部署与扩展** | 远程 Policy Server + 自定义 Inputs/Outputs | ◐ 已跑通 C/S 推理与 LIBERO 客户端；尚未做新本体适配 |

已完成笔记：`episode.md`、`Lerobot.md`、`start_up.md`、`pi05_libero.md`、`inference_and_eval.md`。

**建议下一步（按计划顺序）：进入阶段 2 → 再进阶段 3。**
