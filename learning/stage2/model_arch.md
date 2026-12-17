# Stage 2：本仓 π 模型接口与结构

对应源码：

| 角色 | 路径 |
|------|------|
| 统一数据接口 | `src/openpi/models/model.py` |
| π₀ / π₀.₅ 配置 | `src/openpi/models/pi0_config.py` |
| π₀ / π₀.₅ JAX | `src/openpi/models/pi0.py` |
| π₀-FAST | `src/openpi/models/pi0_fast.py` |
| **PyTorch 实现（推荐对照读）** | `src/openpi/models_pytorch/pi0_pytorch.py` |
| VLM + Action Expert | `src/openpi/models_pytorch/gemma_pytorch.py` |

---

## 1. 模型家族一览

```text
ModelType
├── PI0      Flow Matching 动作专家（连续动作块）
├── PI05     π₀ 升级版（pi05=True）：state 进语言侧；timestep 用 adaRMS
└── PI0_FAST 自回归 + FAST 动作分词（离散 token，不是 flow）
```

| | π₀ | π₀.₅ | π₀-FAST |
|---|---|---|---|
| 动作头 | Flow Matching | Flow Matching | Autoregressive tokens |
| 配置类 | `Pi0Config(pi05=False)` | `Pi0Config(pi05=True)` | `Pi0FASTConfig` |
| PyTorch | `PI0Pytorch` | 同上（`config.pi05`） | 本仓 PyTorch 侧主要覆盖 π₀/π₀.₅ |
| 默认 `action_horizon` | 50（配置默认） | LIBERO 常用 10 | 32 |

你正在用的 `pi05_libero`：`Pi0Config(pi05=True, action_horizon=10, ...)`。

---

## 2. 统一输入接口：`Observation` / `Actions`

所有 π 模型吃同一套结构化输入（由 data transforms / `LiberoInputs` 等先把原始 dict 转成这个形状）。

### 字典形态（transforms 产出）

```python
{
    "image": {
        "base_0_rgb":      [*b, H, W, 3],   # float[-1,1] 或 uint8
        "left_wrist_0_rgb": [*b, H, W, 3],
        "right_wrist_0_rgb": [*b, H, W, 3],  # 没有则常填零图
    },
    "image_mask": {
        "base_0_rgb": bool[*b],
        ...
    },
    "state": float32[*b, s],                 # 本体状态（会 pad 到 action_dim）
    "tokenized_prompt": int32[*b, L],        # 语言指令 token
    "tokenized_prompt_mask": bool[*b, L],
    # 仅 FAST：
    # "token_ar_mask", "token_loss_mask"
    "actions": float32[*b, action_horizon, action_dim],  # 训练时才有
}
```

默认图像键：`IMAGE_KEYS = (base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb)`，分辨率 **224×224**。

### 结构化类型

```python
# src/openpi/models/model.py（节选）

class Observation(Generic[ArrayT]):
    images: dict[str, Float["*b h w c"]]      # [-1, 1]
    image_masks: dict[str, Bool["*b"]]
    state: Float["*b s"]
    tokenized_prompt: Int["*b l"] | None = None
    tokenized_prompt_mask: Bool["*b l"] | None = None
    # FAST only:
    token_ar_mask: Int["*b l"] | None = None
    token_loss_mask: Bool["*b l"] | None = None

# 动作块
Actions = Float["*b ah ad"]   # ah=action_horizon, ad=action_dim
```

`Observation.from_dict()`：把上面的 nested dict 转成 `Observation`；若图像是 `uint8`，会映射到 `[-1, 1]`。

---

## 3. 模型抽象接口：`BaseModel`

```python
# src/openpi/models/model.py

class BaseModelConfig(abc.ABC):
    action_dim: int
    action_horizon: int
    max_token_len: int

    def create(self, rng) -> "BaseModel": ...
    def load(self, params) -> "BaseModel": ...          # JAX / Orbax
    def load_pytorch(self, train_config, weight_path):  # → PI0Pytorch + safetensors
    def inputs_spec(self, *, batch_size=1) -> (Observation, Actions): ...


class BaseModel(nnx.Module, abc.ABC):
    def compute_loss(self, rng, observation, actions, *, train=False) -> Float["*b ah"]: ...
    def sample_actions(self, rng, observation, **kwargs) -> Actions: ...
```

**训练**走 `compute_loss`（或 PyTorch 的 `forward`）；**推理**走 `sample_actions`。

---

## 4. 结构鸟瞰（π₀ / π₀.₅）

```text
                    ┌─────────────────────────────┐
  images (×3)  ──►  │ SigLIP / PaliGemma vision   │──┐
  language tokens─► │ PaliGemma language embed    │──┼─► prefix tokens
                    └─────────────────────────────┘  │
                                                     │  joint transformer
  state ──────────► (π₀: 连续 token / π₀.₅: 进语言) │  (PaliGemma + Action Expert)
  noisy actions ──► action_in_proj + time embed  ───┼─► suffix tokens
  flow time t ────► (π₀: MLP 拼进 action；π₀.₅: adaRMS) │
                                                     ▼
                                              action_out_proj
                                                     ▼
                                         v_t 或最终 action chunk
```

两段序列：

1. **Prefix**：图像 token + 语言 token（彼此全注意力）  
2. **Suffix**：state（π₀）+ 噪声动作序列（因果/块内注意）；**prefix 不 attend 到 suffix**

---

## 5. π₀ vs π₀.₅ 配置差异（接口层）

```python
# src/openpi/models/pi0_config.py（要点）

@dataclasses.dataclass(frozen=True)
class Pi0Config(BaseModelConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 50
    pi05: bool = False
    # pi05=True 时：
    # - discrete_state_input=True：state 进离散语言 token，而不是 suffix 连续 token
    # - action expert 用 adaRMSNorm 注入 flow timestep
    # - max_token_len 默认 200（π₀ 默认 48）
```

---

## 6. PyTorch：`PI0Pytorch`（方便对照结构）

文件：`src/openpi/models_pytorch/pi0_pytorch.py`。

### 6.1 模块组成

```python
class PI0Pytorch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pi05 = config.pi05

        # VLM（PaliGemma）+ 动作专家（Gemma）
        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
        )

        self.action_in_proj = nn.Linear(config.action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, config.action_dim)

        if self.pi05:
            # timestep → adaRMS 条件
            self.time_mlp_in = nn.Linear(...)
            self.time_mlp_out = nn.Linear(...)
        else:
            # state 连续 embedding + (action∥time) MLP
            self.state_proj = nn.Linear(config.action_dim, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(2 * width, width)
            self.action_time_mlp_out = nn.Linear(width, width)
```

`PaliGemmaWithExpertModel`（`gemma_pytorch.py`）：

- `paligemma`：看图 + 语言  
- `gemma_expert`：动作专家（无 embed_tokens，吃 suffix embeds）  
- `embed_image` / `embed_language_tokens` / 联合 `forward`

### 6.2 Prefix / Suffix 编码

```python
def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
    # 每张图 → SigLIP/PaliGemma 图像 token；att_mask=0（互相可见）
    # 语言 token → embed；att_mask=0（与图像全注意）
    return prefix_embs, pad_masks, att_masks


def embed_suffix(self, state, noisy_actions, timestep):
    # π₀: state_proj(state) 作为 1 个 token，然后切断对后面的注意(att=1)
    # 噪声动作 action_in_proj(noisy_actions)
    # 时间：sinusoidal → π₀ 与 action 拼接过 MLP；π₀.₅ 走 time_mlp → adarms_cond
    # 动作序列：首 token att=1（与前面切断），其后 att=0（块内可见）
    return suffix_embs, pad_masks, att_masks, adarms_cond
```

### 6.3 训练：`forward` = Flow Matching 损失

本质：在连续时间 \(t\in(0,1)\) 上插值噪声与真动作，预测速度场 \(u_t\)。

```python
def forward(self, observation, actions, noise=None, time=None) -> Tensor:
    images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(
        observation, train=True
    )
    noise = noise or self.sample_noise(actions.shape, actions.device)
    time = time or self.sample_time(actions.shape[0], actions.device)

    # x_t = t * noise + (1-t) * actions
    # u_t = noise - actions   ← 要回归的目标速度
    time_expanded = time[:, None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions

    prefix_embs, ... = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    suffix_embs, ..., adarms_cond = self.embed_suffix(state, x_t, time)

    # 联合 transformer
    (_, suffix_out), _ = self.paligemma_with_expert.forward(
        attention_mask=...,
        position_ids=...,
        inputs_embeds=[prefix_embs, suffix_embs],
        adarms_cond=[None, adarms_cond],
    )
    v_t = self.action_out_proj(suffix_out[:, -self.config.action_horizon :])
    return F.mse_loss(u_t, v_t, reduction="none")  # [*b, ah, ad]
```

### 6.4 推理：`sample_actions` = 欧拉积分去噪

```python
@torch.no_grad()
def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
    # 1) 先算 prefix，缓存 KV（图像+语言只算一次）
    prefix_embs, ... = self.embed_prefix(...)
    _, past_key_values = self.paligemma_with_expert.forward(
        inputs_embeds=[prefix_embs, None], use_cache=True, ...
    )

    # 2) 从纯噪声 x_T 出发，Euler：x ← x + dt * v_t，t 从 1 → 0
    x_t = noise  # shape [B, action_horizon, action_dim]
    time = 1.0
    dt = -1.0 / num_steps
    while time >= -dt / 2:
        v_t = self.denoise_step(state, prefix_pad_masks, past_key_values, x_t, time)
        x_t = x_t + dt * v_t
        time = time + dt
    return x_t  # 最终动作块
```

`denoise_step`：只跑 **suffix**（带上 cached prefix KV）→ `action_out_proj` 得到速度 \(v_t\)。

---

## 7. 和 LIBERO / 你已跑通链路的关系

```text
LIBERO obs
  → LiberoInputs（字段映射、垫零右腕）
  → Normalize(norm_stats)
  → tokenize prompt
  → Observation
  → PI0/PI05.sample_actions  → Actions [*b, H, D]
  → Unnormalize
  → LiberoOutputs（截断到 7 维）
  → env.step
```

模型内部默认 `action_dim=32`（宽动作空间，方便多机器人共用）；LIBERO 真动作是 7 维，前后靠 pad / 截断。

---

## 8. π₀-FAST 接口差异（简记）

- 仍用 `Observation`，但多了 `token_ar_mask` / `token_loss_mask`  
- `compute_loss`：语言建模式 loss（动作变成 FAST token）  
- `sample_actions`：自回归解码 token → 再 decode 成连续动作  
- 配置：`Pi0FASTConfig`（`src/openpi/models/pi0_fast.py`）

阶段 2 建议：**先把上面 π₀/π₀.₅ + `PI0Pytorch.forward/sample_actions` 吃透**，再读 FAST。

---

## 9. 建议阅读顺序

1. `model.py`：`Observation` / `BaseModel` / 数据 dict 注释  
2. `pi0_config.py`：`pi05` 开关含义  
3. `pi0_pytorch.py`：`embed_prefix` → `embed_suffix` → `forward` → `sample_actions`  
4. `gemma_pytorch.py`：`PaliGemmaWithExpertModel.forward`  
5. （可选）JAX `pi0.py` 对照同名方法  

检验标准：能讲清「图像/语言如何进 prefix、动作噪声如何进 suffix、训练回归什么、推理如何从噪声积到动作块」。
