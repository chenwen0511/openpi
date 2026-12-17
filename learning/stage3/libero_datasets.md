# LIBERO 训练数据集（本机 `dataset/libero`）

路径：`/data/ubuntu/stephen/03-dataset/libero`  
结论：这是约 **33GB** 的 LIBERO **训练用示教数据**（LeRobot 格式），不是仿真代码，也不是 checkpoint。

---

## 基本信息

| 项 | 值 |
|---|---|
| 路径 | `/data/ubuntu/stephen/03-dataset/libero` |
| 体积 | **约 33GB**（几乎全在 `data/*.parquet`） |
| 格式 | LeRobot **v3.0** |
| 机器人 | **Panda** |
| Episode | **1693** |
| 总帧数 | **273465** |
| 任务数 | **40** |
| FPS | **10** |
| 划分 | 全部 `train`（`0:1693`） |

元信息见 `meta/info.json`；任务列表见 `meta/tasks.parquet`；episode 索引见 `meta/episodes/`。

---

## 每帧有什么

| 字段 | 含义 |
|---|---|
| `observation.images.image` | 第三人称相机 256×256×3 |
| `observation.images.image2` | 腕部相机 256×256×3 |
| `observation.state` | 本体状态 **8 维** |
| `action` | 动作 **7 维** |
| `task_index` / `episode_index` / `frame_index` 等 | 任务与轨迹索引 |

本机这份**没有单独的 `videos/` 目录**——图像写在 parquet 里，所以体积到约 33GB。

---

## Parquet 是什么

**Parquet**（Apache Parquet）是一种常见的**列式存储**数据文件格式，扩展名一般是 `.parquet`。

和 CSV 按「一行一行」存不同，它按「一列一列」压缩存储，适合：

- 表格型大数据（状态、动作、时间戳等）  
- 只读其中几列时更快、更省空间  
- 和 Python（pandas / pyarrow / polars）对接方便  

在本数据集里：`data/chunk-xxx/file-xxx.parquet` 就是一张张表，存每帧的 `observation.state`、`action`、索引，以及（本机这份）嵌进去的图像等。LeRobot 用它来组织机器人示教轨迹。

一句话：**Parquet ≈ 高效的二进制表格文件，不是视频格式。**

---

## 40 个任务对应什么

正好覆盖 LIBERO 评测里常见的四类（各约 10 个），例如：

- **Spatial**：各类「拿黑碗放到盘子上」（碗的位置不同）  
- **Object**：拿 soup / ketchup / milk… 放进篮子  
- **Goal**：开抽屉、开灶、放酒瓶等  
- **Libero 10**：多步任务（两罐放篮子、杯子进微波炉等）

也就是评测时那些语言指令对应的**示教轨迹集合**。

---

## 在流水线里干什么

```text
dataset/libero（学） → 微调 π₀.₅ → pi05_libero 权重
                              ↓
                    third_party/libero（考）仿真评测
```

| 路径 | 角色 |
|------|------|
| `/data/ubuntu/stephen/03-dataset/libero` | 模仿学习 / 微调的**训练数据** |
| `third_party/libero` | LIBERO **仿真评测**源码 |
| `pi05_libero` checkpoint | 已微调好的**权重** |

---

## 和官方微调配置的关系

官方 `pi05_libero` 训练配置默认指向 HF 上的 `physical-intelligence/libero`。  
本机这份是已转好的同类 LeRobot 数据。

若要用本机数据训 openpi，需确认字段名是否与 `LeRobotLiberoDataConfig` 的映射一致：

- 本机常见字段：`observation.images.image` / `observation.images.image2` / `observation.state` / `action`  
- 官方转换脚本示例里常见：`image` / `wrist_image` / `state` / `actions`  

不一致时要在 data config 的 `RepackTransform`（或等价映射）里改 key。

---

## 一句话

**33GB = 1693 条 Panda 双相机示教，40 个 LIBERO 任务，给训练用的 LeRobot 数据包。**
