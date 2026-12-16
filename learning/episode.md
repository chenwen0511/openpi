# DeepWiki Q&A with Code Context for Repository: Physical-Intelligence/openpi
## Q1
episode在机器人学习语境下是什么意思
### Answer
Answer in Chinese. Search codebase for "episode" usage in openpi.Read runtime.py and environment.py briefly for episode usage in inference context.Answer in Chinese, concise.在机器人学习语境中，**episode（回合/片段）**指机器人从初始状态开始执行任务、直到任务完成（成功或失败）或被终止的一次完整交互过程。一个 episode 就是一条轨迹（trajectory）：由一系列按时间排列的 `(observation, action)` 步（timestep）组成。

在 openpi 代码库中可以看到这个概念的两种典型用法：

**1. 推理/评估时**：`Runtime` 循环按 episode 运行——每个 episode 开始时调用 `environment.reset()` 和 `agent.reset()`，然后逐步执行"获取观测 → 策略推理 → 施加动作"，直到 `is_episode_complete()` 返回 True 或达到 `max_episode_steps`。 openpi:50-59 openpi:19-24 

**2. 训练数据时**：数据集中的每条轨迹就是一个 episode。例如 DROID 的 RLDS 数据加载器按 episode 过滤（只保留文件名含 "success" 的成功轨迹），并用 `recording_folderpath--file_path` 唯一标识每个 episode，再通过 filter dict 保留 episode 内指定范围的帧。 openpi:72-77 openpi:367-369 

关键要点：
- 一个 episode = 一次任务尝试的完整记录，长度可变
- 训练时模型并不输入整个 episode，而是从 episode 中采样单个时间步及其后续 `action_horizon` 步的动作块（action chunk） openpi:173-192 
- 在 LeRobot 数据格式中，episode 也是数据组织的基本单位（每个 episode 对应一段视频和一条时间索引序列）

## Q2
episode包含很多的观测 动作，这样的序列是吗？
### Answer
Simple confirmation question. Answer in Chinese, concise.是的，一个 episode 本质上就是一个**时间步序列**，每个时间步包含观测（observation）和动作（action），通常还附带奖励、终止标志等信息。

结构大致是：

```
episode = [
  (obs_0, action_0),
  (obs_1, action_1),
  ...
  (obs_T, action_T),
]
```

- `obs_t`：第 t 步的观测，比如相机图像、机器人关节状态、语言指令等
- `action_t`：第 t 步执行的动作，比如关节目标位置、夹爪开合
- `T`：episode 长度，可变，直到任务完成或被截断

在 openpi 的 DROID 数据加载代码中也能看到这一点：episode（代码里叫 `traj`）有 `traj["actions"]` 这样的字段，形状是 `[traj_len, action_dim]`，即整条轨迹所有步的动作序列；训练时再从里面切出 action chunk。 openpi:173-192 

补充一点：在 RLDS/LeRobot 这类数据格式里，episode 除了逐帧的观测和动作，通常还带 episode 级元数据（如文件路径、是否成功），openpi 就用这些元数据来过滤和标识 episode。 openpi:72-77

## Q3
episode是否最终到达终止状态，是怎么确定的
### Answer
Question: how is episode termination determined? Look at runtime.py and environment.py.Answer in Chinese.在 openpi 中，episode 的终止由两个条件决定，任一满足即结束（见 `Runtime._step`）：

1. **环境主动报告完成**：每步执行完动作后调用 `environment.is_episode_complete()`，返回 `True` 就结束。这是一个抽象方法，由具体环境实现——可以基于任务成功/失败判定、人工干预信号等，注释明确说明成功或失败都算完成。 openpi:19-24 openpi:89-92 

2. **达到最大步数上限**：如果构造 `Runtime` 时传了 `max_episode_steps > 0`，当 `_episode_steps >= max_episode_steps` 时强制截断，防止 episode 无限运行。 openpi:89-92 

满足条件后调用 `mark_episode_complete()` 把 `_in_episode` 置为 `False`，主循环退出，触发 `on_episode_end()` 回调，然后进入下一个 episode（直到 `num_episodes` 跑完）。 openpi:46-48 openpi:63-78 

需要注意的两点：

- **终止判定不在策略（agent）侧**，而在环境侧。策略只负责输出动作，是否结束由环境说了算——这符合机器人学习的惯例，因为"任务是否成功"通常需要外部判据（如物体是否到位、人工按键确认）。
- **训练数据中的 episode 长度是录制时就固定的**（示教者停止采集即结束），不存在运行时终止判定；上面的机制只适用于推理/评估阶段。

## Q4
episode 或者trajtory
### Answer
User asks about "episode 或者 trajectory" — likely asking the difference/relationship between the two terms. Answer in Chinese, concise.在机器人学习语境中，**episode 和 trajectory（轨迹）基本是同一个东西**，只是侧重点不同：

- **episode**：强调"一次完整的任务尝试"这个事件——有明确的开始（reset）和结束（成功/失败/截断）。是强化学习沿袭下来的术语。
- **trajectory**：强调数据本身——即这次尝试记录下来的 `(obs, action)` 时间序列。

所以一个 episode 产生一条 trajectory；说"过滤轨迹"和说"过滤 episode"指的是同一批数据。

在 openpi 代码里两个词也确实混用：

- 运行时侧用 episode：`_run_episode()`、`is_episode_complete()`、`on_episode_end()` openpi:50-59 
- 数据集侧用 trajectory：DROID 加载器里变量名是 `traj`，字段是 `traj["actions"]`、`traj["traj_metadata"]["episode_metadata"]`——注意元数据里仍叫 `episode_metadata`，说明 RLDS 格式层面把这条记录称为 episode，而代码处理时把它当作 traj openpi:72-77 openpi:173-192 

细微差别：trajectory 有时可以指 episode 的一个**片段**（比如从中间截取的子序列），不一定包含完整的首尾；而 episode 一定是有始有终的完整回合。但在大多数论文和代码库里，两者可互换使用。

## Q5
与强化学习rollout的区别
### Answer
Question: difference between episode/trajectory and RL "rollout". Answer in Chinese, concise. No tools needed really — conceptual question. Maybe cite runtime code briefly.**Rollout（展开/采样）**和 episode/trajectory 是紧密相关但层次不同的概念：

- **Rollout 是动作/过程**：指"让策略在环境里跑一遍"这个行为本身——从初始状态出发，反复执行 `policy(obs) → action → env.step()`，直到终止。它强调的是**采样数据的过程**。
- **Episode/trajectory 是结果**：rollout 跑完一遍后产出的那条 `(obs, action, reward, ...)` 序列就是一条 trajectory，对应一个 episode。

简单说：**一次 rollout 产生一条 trajectory（一个 episode）**。

其他细微差别：

1. **Rollout 可以是部分的**：RL 里常说 "rollout for n steps" 或 "n-step rollout"，即只展开 n 步就停，不要求到达终止状态。这种部分展开产生的是 trajectory 片段，不构成完整 episode。而 episode 一定有始有终。

2. **Rollout 可以批量**：RL 训练常说 "collect a batch of rollouts"，指并行跑多个环境采样多条轨迹。openpi 的 `Runtime` 循环本质上就是在做 rollout——`_run_episode()` 每跑一次就是一次 rollout。 openpi:50-59 

3. **语境差异**：
   - 强化学习（PPO、SAC 等在线算法）：常说 rollout，因为重点是"用当前策略去环境里采样新数据"
   - 模仿学习/离线数据（openpi 的主要场景）：常说 episode/trajectory，因为数据是预先录制好的示教，不存在"用策略去 rollout"的过程——训练时直接从存储的 episode 里采样帧和 action chunk openpi:173-192 

4. **同义词提示**：在机器人论文里 "policy rollout" 也常直接指"部署策略跑一次任务"，此时一次 rollout ≈ 一个 evaluation episode，两者几乎等价。

总结：rollout 偏动词（采样过程），episode/trajectory 偏名词（采样结果）；rollout 可以不完整，episode 必然完整。
