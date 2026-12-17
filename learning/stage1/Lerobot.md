# DeepWiki Q&A with Code Context for Repository: Physical-Intelligence/openpi
## Q1
什么是测评平台？
### Answer
User asks in Chinese: "什么是测评平台？" (What is an evaluation platform?) Context: openpi repo wiki. Search codebase for evaluation-related concepts.The user asks "什么是测评平台？" — "What is an evaluation platform?" In openpi context, likely refers to LIBERO benchmark / evaluation environments. Check glossary wiki page maybe. Quick answer: in openpi, evaluation platforms are benchmark environments like LIBERO used to evaluate policies. Let me check the LIBERO example briefly.Answer in Chinese: explain "测评平台" in openpi context = evaluation/benchmark platform like LIBERO, plus robot platforms (DROID, ALOHA) used for evaluation. Keep concise with citations.在 openpi 的语境中，"测评平台"（evaluation/benchmark platform）指用于**标准化评估 VLA 策略（policy）性能的仿真基准环境**。它提供一个受控的机器人仿真环境，让训练好的模型在其中执行一系列任务，并统计成功率等指标。

## openpi 中的测评平台

openpi 主要集成了 **LIBERO** 作为测评平台——这是一个面向终身机器人学习的基准，包含以物体为中心的桌面操作任务 openpi:1-3 。

LIBERO 包含 4 个任务套件（task suites），每个 10 个任务：

| 套件 | 侧重点 |
|------|--------|
| `libero_spatial` | 空间推理 |
| `libero_object` | 物体识别 |
| `libero_goal` | 目标理解 |
| `libero_10` | 综合难任务 |

## 测评的工作方式

测评采用**客户端-服务器架构**，通过 Docker Compose 运行两个容器 openpi:4-33 ：

```mermaid
graph LR
    SIM["LIBERO 仿真环境<br/>(MuJoCo, runtime 容器)"] -- "观测 obs" --> WS["WebSocket"]
    WS -- "infer()" --> SERVER["策略服务器<br/>serve_policy.py"]
    SERVER -- "动作 actions" --> WS
    WS --> SIM
```

1. **策略服务器**：`scripts/serve_policy.py --env LIBERO` 加载 checkpoint，监听 8000 端口 openpi:14-21 
2. **仿真客户端**：`examples/libero/main.py` 运行 LIBERO 环境，把观测（图像、状态、任务指令）发给服务器，拿回动作执行 openpi:50-62 
3. **数据转换**：`LiberoInputs`/`LiberoOutputs` 在 `src/openpi/policies/libero_policy.py` 中负责观测→模型输入、模型输出→7 维动作的映射

## 测评结果

例如 π₀.₅ 在 LIBERO 上微调 30k 步后的成功率：Spatial 98.8、Object 98.2、Goal 98.0、Libero-10 92.4，平均 96.85 openpi:69-71 。

除 LIBERO 外，ALOHA 仿真器（`examples/aloha_sim`）也可作为测评环境；而 DROID、ALOHA Real、UR5 属于真实机器人平台，用于实际部署评估而非标准化基准 openpi:183-189 。

## Q2
介绍下libero测评环境
### Answer
Read libero example files for details.I have enough. Write answer in Chinese.## LIBERO 测评环境介绍

LIBERO 是 openpi 集成的标准化仿真测评基准，来自 [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)，以 git submodule 形式放在 `third_party/libero` openpi:1-11 。它基于 MuJoCo/robosuite 的桌面操作仿真，用 `OffScreenRenderEnv` 离屏渲染，无需显示窗口 openpi:189-196 。

### 任务套件

通过 `--args.task-suite-name` 选择，共 5 个套件 openpi:34-36 ：

| 套件 | 任务数 | 最大步数 | 侧重点 |
|------|--------|----------|--------|
| `libero_spatial`（默认） | 10 | 220 | 空间关系推理 |
| `libero_object` | 10 | 280 | 物体识别与操作 |
| `libero_goal` | 10 | 300 | 目标条件理解 |
| `libero_10` | 10 | 520 | 长时程综合任务 |
| `libero_90` | 90 | 400 | 大规模任务集 |

步数上限按各套件最长训练示范轨迹设定 openpi:60-71 。

### 测评流程（`examples/libero/main.py`）

```mermaid
graph TD
    A["遍历套件中每个任务"] --> B["加载任务初始状态<br/>get_task_init_states"]
    B --> C["每个任务跑 50 次 rollout<br/>num_trials_per_task=50"]
    C --> D["前 10 步发 dummy action<br/>等物体下落稳定"]
    D --> E["观测预处理:<br/>agentview + wrist 图像旋转180°<br/>resize 到 224x224"]
    E --> F["WebSocket 发给策略服务器<br/>client.infer() 取回 action chunk"]
    F --> G["每 5 步重新规划<br/>replan_steps=5"]
    G --> H{"done?"}
    H -- "否" --> E
    H -- "是" --> I["记录成功, 保存 mp4 回放"]
```

关键细节：

- **观测**：`agentview_image`（第三人称）+ `robot0_eye_in_hand_image`（腕部），均旋转 180° 以匹配训练预处理；状态为 8 维（eef 位置 3 + 轴角 3 + 夹爪 2） openpi:113-141 
- **动作**：7 维（6 维 eef delta + 1 维夹爪），dummy action 为 `[0]*6 + [-1]` openpi:17-18 
- **渲染分辨率**：256（与训练数据一致），输入模型前缩放到 224 openpi:18-28 
- **可复现性**：固定 seed=7，seed 会影响物体位置 openpi:45-50 
- **输出**：每次 rollout 保存 `rollout_<任务>_<success|failure>.mp4` 到 `data/libero/videos`，并实时打印成功率 openpi:167-185 

### 运行方式

推荐 Docker Compose，一条命令同时起策略服务器和仿真客户端 openpi:19-24 ：

```bash
SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build
```

也可手动分两个终端：客户端 `python examples/libero/main.py`（需 Python 3.8 独立 venv），服务器 `uv run scripts/serve_policy.py --env LIBERO` openpi:39-62 。

### 参考成绩

`pi05_libero` checkpoint（`gs://openpi-assets/checkpoints/pi05_libero/`）微调 30k 步：Spatial 98.8 / Object 98.2 / Goal 98.0 / Libero-10 92.4，平均 **96.85%** openpi:64-71 。

## Q3
aloha测评环境介绍下
### Answer
Search aloha_sim example files.Empty results — maybe aloha_sim doesn't exist in this repo version. Search for aloha references.The examples dir listing returned empty — odd. Maybe list_dir failed silently. Try listing root and reading README aloha sections, plus serve_policy.py and aloha_policy.py.The repo index seems to lack examples/aloha_sim directory (list_dir returned empty for examples). The README references examples/aloha_sim and examples/aloha_real but they may not be indexed. Check config.py aloha entries quickly? I have limited iterations. I can answer based on what I have: ALOHA_SIM env mode, pi0_aloha_sim checkpoint, aloha_policy transforms, README mentions. Maybe grep for aloha_sim in config.py to get task names.The examples directory isn't in the index (list_dir showed no examples/ at root — actually root listing didn't show examples/ or third_party/, meaning index excludes them). So aloha_sim example files aren't available. Answer based on serve_policy.py, aloha_policy.py, README, config.py mentions. Note limitation.## ALOHA 测评环境介绍

ALOHA 是斯坦福开源的**双臂遥操作机器人平台**（[tonyzhaozh.github.io/aloha](https://tonyzhaozh.github.io/aloha/)），在 openpi 中它既是真实机器人部署平台，也通过 MuJoCo 仿真器（ALOHA Sim）作为测评环境使用。

### 两种模式

`serve_policy.py` 的 `EnvMode` 区分了两个 ALOHA 环境 openpi:14-21 ：

| 模式 | 用途 | 默认 checkpoint |
|------|------|-----------------|
| `ALOHA` | 真实双臂机器人 | `pi05_aloha` → `pi05_base` |
| `ALOHA_SIM` | MuJoCo 仿真测评 | `pi0_aloha_sim` → `gs://openpi-assets/checkpoints/pi0_aloha_sim` |

启动仿真测评服务器：`uv run scripts/serve_policy.py --env ALOHA_SIM`（这也是 `env` 参数的默认值） openpi:43-43 。

### 观测与动作空间

与 LIBERO 的单臂 7 维动作不同，ALOHA 是**双臂 14 维**系统，由 `src/openpi/policies/aloha_policy.py` 处理数据转换：

- **状态**：14 维 = 左臂 6 关节 + 左夹爪 1 + 右臂 6 关节 + 右夹爪 1 openpi:159-163 
- **相机**：4 路 —— `cam_high`（顶部主视角）、`cam_low`、`cam_left_wrist`、`cam_right_wrist`，缺失的腕部相机用黑图填充并置 `image_mask=False` openpi:38-40 
- **动作**：14 维关节目标，模型输出只取前 14 维 openpi:98-101 

### 坐标系适配（`adapt_to_pi`）

ALOHA 的关节/夹爪空间与 π 模型预训练用的内部空间不同，`AlohaInputs`/`AlohaOutputs` 默认做双向转换 openpi:34-36 ：

- **关节翻转**：`_joint_flip_mask` 对部分关节取反 openpi:104-106 
- **夹爪变换**：ALOHA 运行时把夹爪位置转到线性空间，代码用 Interbotix 的几何参数（arm_length=0.036, horn_radius=0.022）反解回弧度，再归一化到 π₀ 的 (0.5476, 1.6296) 区间 openpi:117-137 

### 可用模型

- `pi0_aloha_sim`：仿真测评专用 checkpoint openpi:64-67 
- 真机专家 checkpoint：`pi0_aloha_towel`（叠毛巾）、`pi0_aloha_tupperware`（取食物）、`pi0_aloha_pen_uncap`（拔笔帽） openpi:77-79 

### 说明与局限

README 指向 `examples/aloha_sim` 和 `examples/aloha_real` 两个示例目录 openpi:183-189 ，但当前代码索引未包含 `examples/` 下除 LIBERO 外的文件内容，因此仿真客户端脚本（任务定义、rollout 循环、成功率统计）的具体实现细节无法确认。如需查看这些文件，建议启动 Devin 会话访问完整仓库。

## Q4
其他几个真机测评 也介绍一下
### Answer
User asks about other real-robot eval platforms: DROID, ALOHA Real, UR5. Search for droid_policy, ur5 example, README sections.Need droid_policy.py, README droid/remote inference sections, roboarena_config maybe. Read droid_policy.py and README relevant lines, docs/remote_inference.md.Need info on ALOHA real and UR5 examples — but examples dir not indexed except libero. Check roboarena_config briefly? Probably enough. Also check README lines around 180-200 for examples list and docs. Maybe grep for "aloha_real" or check docs dir listing.One iteration left. Read README lines 110-130 and 180-290 for real robot sections, and config.py around 768/923 for aloha/ur5 configs.Compose answer on real-robot eval platforms: DROID, ALOHA Real, UR5. Cite what I have.## openpi 的真机测评平台

除 LIBERO/ALOHA Sim 仿真外，openpi 支持三个真机平台：**DROID、ALOHA Real、UR5**。它们都走同一套远程推理架构——机器人端跑轻量客户端，模型在 GPU 服务器上通过 WebSocket 返回 action chunk openpi:1-20 。

### 1. DROID（Franka 单臂移动操作平台）

DROID 是社区广泛使用的真机测评平台：Franka Panda 7 自由度机械臂 + 移动底盘，配套有大规模公开数据集 [droid-dataset.github.io](https://droid-dataset.github.io/)。

- **观测**：`exterior_image_1_left`（第三人称）+ `wrist_image_left`（腕部）+ 7 维关节位置 + 1 维夹爪，状态拼接为 8 维 openpi:10-18 
- **动作**：8 维（`DroidOutputs` 只取模型输出前 8 维） openpi:77-81 
- **相机映射**：π₀/π₀.₅ 模型下映射为 `base_0_rgb` + `left_wrist_0_rgb`，右腕相机用黑图填充并 mask 掉；π₀-FAST 则用 `base_0_rgb`/`base_1_rgb`/`wrist_0_rgb` 布局 openpi:47-58 
- **默认 checkpoint**：`pi05_droid`（`gs://openpi-assets/checkpoints/pi05_droid`），用 knowledge insulation 训练，推理快且语言跟随好 openpi:68-71 
- **其他 checkpoint**：`pi0_fast_droid`（0-shot 桌面任务，泛化性最好）、`pi0_droid`（推理更快但指令跟随较弱） openpi:75-81 
- 启动：`uv run scripts/serve_policy.py --env DROID`，机器人端集成方式见 `examples/droid/README.md` openpi:114-116 

### 2. ALOHA Real（双臂真机）

- 启动：`uv run scripts/serve_policy.py --env ALOHA`，默认加载 `pi05_base` + `pi05_aloha` 配置 openpi:60-63 
- 数据格式与 ALOHA Sim 相同：14 维双臂状态/动作、4 路相机（`cam_high`/`cam_low`/双腕），经 `aloha_policy.py` 做关节翻转和夹爪线性↔角度空间转换 openpi:38-40 
- **专家 checkpoint**：`pi0_aloha_towel`（叠毛巾）、`pi0_aloha_tupperware`（开盒取物）、`pi0_aloha_pen_uncap`（拔笔帽，基于公开数据） openpi:77-79 
- `examples/aloha_real/README.md` 还包含如何把自己的 ALOHA 数据转成 LeRobot 格式并微调的完整流程（参考 `pi0_aloha_pen_uncap` 训练配置） openpi:767-778 

### 3. UR5（Universal Robots 单臂）

README 在示例列表中提供了 `examples/ur5` 目录 openpi:183-189 ，但 `serve_policy.py` 的 `EnvMode` 没有 UR5 专用模式——它需要像自定义平台一样，用 `policy:checkpoint` 方式指定 config 和 checkpoint 起服务，客户端侧自行构造观测字典 openpi:14-20 。

### 通用客户端模式

所有真机平台共用 `openpi_client.websocket_client_policy`：客户端把图像 resize 到 224×224 转 uint8，连同未归一化的 state 和 prompt 发给服务器，拿回 `(action_horizon, action_dim)` 的 action chunk，开环执行 N 步后再重新请求 openpi:43-68 。无机器人时可用 `examples/simple_client` 发随机观测测试连通性 openpi:118-118 。

### 局限说明

`examples/droid`、`examples/aloha_real`、`examples/ur5` 目录的具体文件内容未被当前代码索引收录，因此各平台的客户端脚本细节（控制频率、任务定义、安全逻辑）无法确认。如需查看，建议启动 Devin 会话访问完整仓库。

## Q5
Lerobot请详细的介绍一下，
### Answer
User asks about LeRobot in openpi context. Search for LeRobot references: LeRobotAlohaDataConfig, data conversion scripts, lerobot dataset format.I have enough context. Maybe quickly check the conversion script example and pyproject lerobot dependency. Read examples/libero/convert_libero_data_to_lerobot.py briefly? It's in examples which may not be indexed. Try reading it plus pyproject lines.I have enough to write a detailed answer about LeRobot in openpi.## LeRobot 在 openpi 中的角色

LeRobot 是 HuggingFace 开源的机器人学习框架/数据格式。在 openpi 中，**LeRobot 数据集格式是所有微调训练的标准数据格式**——除了超大规模 DROID 数据用 RLDS 外，所有训练配置都通过 `lerobot` 库（pinned 到特定 commit 的 git 依赖）加载 `LeRobotDataset` openpi:68-71 。

### 数据格式约定

openpi 对 LeRobot 数据集有明确的字段约定（见 `examples/libero/convert_libero_data_to_lerobot.py`） openpi:43-74 ：

- **图像**：dtype 必须为 `"image"`，任意命名（如 `image`、`wrist_image`）
- **状态**：`state`（float32，如 LIBERO 的 8 维）
- **动作**：`actions`（float32，如 LIBERO 的 7 维）
- **任务**：每帧通过 `task` 字段存语言指令，存入 `dataset.meta.tasks`
- 需指定 `robot_type` 和 `fps`（LIBERO 用 10Hz）

### 数据加载管线

`create_torch_dataset` 用 `LeRobotDataset` 加载数据，核心机制是 `delta_timestamps`——按 `action_horizon` 把 `action_sequence_keys`（默认 `"action"`）展开成动作 chunk openpi:130-151 ：

```mermaid
graph LR
    A["LeRobotDataset<br/>(HF Hub 或本地)"] --> B["PromptFromLeRobotTask<br/>task_index → prompt"]
    B --> C["RepackTransform<br/>数据集key → 推理key"]
    C --> D["DataTransforms<br/>LiberoInputs 等"]
    D --> E["Normalize<br/>norm_stats"]
    E --> F["ModelTransforms<br/>tokenize/pad"]
```

- `prompt_from_task=True` 时，用 `PromptFromLeRobotTask` 从 `task_index` 查 `meta.tasks` 得到 prompt openpi:309-324 
- `RepackTransform` 把数据集里的 key 映射成推理管线用的 key（如 `image` → `observation/image`），只在训练时应用 openpi:301-313 

### 三个 LeRobot 数据配置

`src/openpi/training/config.py` 提供三个 `DataConfigFactory` 实现：

| 配置类 | 用途 | 特点 |
|--------|------|------|
| `LeRobotLiberoDataConfig` | LIBERO 微调模板 | 官方推荐复制改造的模板，注释最详细 openpi:281-287  |
| `LeRobotAlohaDataConfig` | ALOHA 数据 | 支持 `use_delta_joint_actions`（关节转 delta、夹爪保持绝对值）和 `adapt_to_pi` 坐标转换 openpi:228-238  |
| `LeRobotDROIDDataConfig` | 自定义 DROID 数据 | 假设关节速度动作，不做 delta 转换 openpi:426-431  |

### 完整微调流程

README 给出的三步流程 openpi:124-139 ：

1. **转换数据**：参考 `convert_libero_data_to_lerobot.py`，用 `LeRobotDataset.create()` + `add_frame()` + `save_episode()` 写入，可选 `push_to_hub` 上传 HF Hub；输出到 `$HF_LEROBOT_HOME`
2. **定义配置 + 算归一化统计**：`uv run scripts/compute_norm_stats.py --config-name pi05_libero`
3. **训练**：`uv run scripts/train.py pi05_libero --exp-name=my_experiment`

### 实际使用示例

- `pi05_droid_finetune`：`repo_id="your_hf_username/my_droid_dataset"`，复用 `pi05_droid` 的 norm stats openpi:895-918 
- `pi0_aloha_sim`：直接用 HF 上的 `lerobot/aloha_sim_transfer_cube_human` 数据集 openpi:922-932 
- `pi0_aloha_pen_uncap`：`physical-intelligence/aloha_pen_uncap_diverse`，演示自定义 repack 映射多相机 openpi:769-797 

### 与 RLDS 的关系

LeRobot 格式适合中小数据集（几十小时级）；完整 DROID 这种大规模数据用 `RLDSDroidDataConfig` 走 RLDS/TFDS 管线（`num_workers=0`，内部多进程） openpi:861-894 。转换脚本本身也用 `tensorflow_datasets` 读 RLDS 源数据再写成 LeRobot 格式 openpi:76-91 。

## Q6
我指的是lerobot这个库，参考大模型的transformers库
### Answer
User asks about the LeRobot library itself (like transformers for LLMs). Answer generally, plus how openpi uses it. No need for heavy search; maybe check pyproject dependency already known. Answer in Chinese.## LeRobot 库介绍

[LeRobot](https://github.com/huggingface/lerobot) 是 HuggingFace 开源的机器人学习库，定位确实类似 transformers 之于 NLP——它想把机器人学习的数据、模型、训练、评测统一到一个框架里，降低复现和分享的门槛。

### 核心组成

**1. `LeRobotDataset` —— 统一数据格式（最核心的部分）**

类比 transformers 的 `datasets`，LeRobot 定义了一套标准化的机器人数据集格式：

- **存储结构**：视频帧存为 mp4（`observation.images.*`），数值数据（state/action）存为 parquet，元信息（fps、robot_type、tasks、episodes 索引）存为 `meta/info.json` 等 JSON 文件
- **Hub 集成**：数据集以 `repo_id`（如 `lerobot/aloha_sim_transfer_cube_human`）托管在 HuggingFace Hub，一行代码下载/流式加载
- **时间索引**：`delta_timestamps` 参数可以按 fps 取相对时间偏移的帧——openpi 正是用它把 `action` 展开成 `action_horizon` 长度的动作 chunk openpi:130-151 
- **任务表**：`dataset.meta.tasks` 存 `task_index → 语言指令` 映射，openpi 的 `PromptFromLeRobotTask` 据此提取 prompt openpi:309-324 

**2. 模型库**

类似 transformers 的 `AutoModel`，LeRobot 提供统一的 `Policy` 抽象和预训练实现：ACT、Diffusion Policy、TDMPC、VQ-BeT，以及后来的 π₀/π₀-FAST 移植版。都支持 `from_pretrained` 风格的加载。

**3. 机器人硬件抽象**

`Robot` 基类 + 各机械臂/遥操作设备驱动（Aloha、Koch、SO-100、Moss 等），统一 `connect()` / `teleop_step()` / `capture_observation()` 接口，让同一套数据采集和推理代码跑在不同硬件上。

**4. 训练与评测脚本**

`lerobot train` / `lerobot eval` CLI，内置 PushT、ALOHA、xarm 等仿真评测环境，以及 wandb 集成。

### 与 transformers 的类比

| transformers | LeRobot |
|---|---|
| `datasets` + Hub | `LeRobotDataset` + Hub |
| `AutoModel.from_pretrained` | `Policy.from_pretrained` |
| `Trainer` | `lerobot train` |
| tokenizer | 相机/状态/动作的标准化 schema |
| NLP 任务 | 机器人操控任务 |

### 在 openpi 中的使用方式

openpi **只用 LeRobot 的数据格式部分**，不用它的模型和训练框架（openpi 有自己的 JAX/Flax 训练栈）。具体是：

- 依赖 pinned 到特定 commit 的 git 版本 openpi:68-71 
- 训练数据统一要求转成 LeRobot 格式，用 `LeRobotDataset.create()` + `add_frame()` + `save_episode()` 写入 openpi:43-74 
- 加载时用 `LeRobotDatasetMetadata` 读 fps/tasks，用 `delta_timestamps` 取动作序列 openpi:130-151 

也就是说，LeRobot 在 openpi 里扮演的是"机器人界的 datasets"角色——一个社区通用的数据交换格式，让 ALOHA、DROID、LIBERO 等不同来源的数据能以同一套管线进入训练。
