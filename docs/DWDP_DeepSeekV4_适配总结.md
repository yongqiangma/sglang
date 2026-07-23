# DeepSeek-V4-Flash-FP8 在 DWDP 下的适配与修复总结（base main）

> 目标：让
> `python -m sglang.launch_server --tp 4 --dwdp-size 4 --chunked-prefill-size 16384 --max-running-requests 256 --cuda-graph-backend-prefill=disabled --model .../DeepSeek-V4-Flash-FP8/`
> 在 **sglang_base（分支 main）** 上端到端起服（打印
> `The server is fired up and ready to roll!`），并返回**语义连贯**的多 token 回复。
> 按 SKILL.md「改一处 → 起服 → 看首个失败帧 → 再改」的收敛式循环推进，
> 每个独立问题都单独：现象 → 根因 → 修复+相关代码 → 定位手段 → 单独 commit。

---

## 1. 背景

### 1.1 模型

DeepSeek-V4-Flash-FP8：

- `architectures = ["DeepseekV4ForCausalLM"]`，`model_type = deepseek_v4`；
- MoE 为 **FP8 block-quant**（block `[128,128]`），**256 个路由专家 + 1 个共享
  专家**，共 **43 个 MoE 层**，`num_experts_per_tok = 6`；
- 其它特性：`hc_mult = 4`、`num_hash_layers`（hash-routed 层，top-k 依赖 token id）；
- 关键细节：checkpoint 里 **`wo_a` 投影是 BF16**，而模型其余投影都是 FP8——
  这一点后面是 FIX 5.2 的根因。

### 1.2 DWDP 拓扑（本次运行环境）

`--dwdp-size == --tp == 4`。`_handle_dwdp()`（`server_args.py`）在启动早期强制：

```
dp_size=4, enable_dp_attention=True, enable_dp_attention_local_control_broadcast=True,
enable_dp_lm_head=True, moe_dense_tp_size=1, ep_size=moe_ep_size=4, moe_dp_size=1,
moe_a2a_backend="none", SGLANG_SCHEDULER_SKIP_ALL_GATHER=True, disable_cuda_graph=True
```

并 `assert speculative_algorithm is None`、`pp_size == 1`。效果：**每个 rank 完全
数据并行**，各自处理自己的 token，forward 路径**没有任何跨 rank 的
all-to-all / all-reduce / combine**。

### 1.3 Composite VA（理解后续 bug 的前提）

DWDP 把专家权重摆进一段**连续虚拟地址（composite VA）**，让每个 MoE kernel 都以为
自己看到完整的 `[256, ...]` 全专家张量，实际底层是三段拼接（`weight_buffer.py`）：

```
composite VA  =  [ pre_region ][    mnnvl_region     ][ post_region ]
                  本 rank 之前的远端专家   本 rank 本地专家（零拷贝）   本 rank 之后的远端专家
                  （双缓冲页池预取）        （fabric handle）           （双缓冲页池预取）
```

- **本地专家**（dwdp=4 时每 rank 64 个）落在 `mnnvl_region`，直接映射本 rank 显存，
  **零拷贝、恒正确**；**远端专家**（其余 192 个）由双缓冲页池运行时 P2P 预取。
- 这决定了一个反复出现的特征：**坏的总是"远端专家"，本地专家恒对**——错误输出
  往往是"语法通顺、语义半对半错"的连贯乱码，而非崩溃 / 全 NaN。

### 1.4 约束（贯穿全程）

- **decode / prefill CUDA graph 全程 disabled**（DWDP 强制 `disable_cuda_graph=True`），
  不涉及图捕获 / replay。
- **最小侵入**：所有改动严格用 `dwdp_size > 1` 门控，非 DWDP 的普通 V4（TP4）
  与其它模型逐字不变，也不回归 gpt-oss 的 DWDP。
- **先定位首个失败帧再改**，不套用历史 gpt-oss 的 `wait_prefetch` 修法（除非
  traceback 真指向它）。

---

## 2. 类别 A：DWDP 框架级运行时正确性（base main 已在上游）

历史适配（旧仓 `sglang@dwdp-0625` 的 commit `2372afe7b8`）里有 3 处**框架级、
与具体模型无关**的运行时正确性修复。**本轮在 sglang_base（main）上核对，这三处已
被上游吸收，无需重做**，仅在此登记位置以便回溯：

| # | 现象（历史） | 根因 | base main 的落点 |
|---|------|------|--------|
| A1 | decode 阶段连贯乱码 | 双缓冲预取只在 extend 打头，decode 复用上轮尾部两层的远端专家 | `model_runner.py:1445` 无条件调 `dwdp_mgr.prefetch_first_layers()`（DWDP 强制 eager，decode 必达） |
| A2 | 连贯乱码（远端专家被覆盖） | WAR 事件记到了另一个槽，`layer+2` 预取在本层还在读时就覆盖同槽 | `weight_manager.py:120` `record_compute_and_prefetch_next` 记 `_consume_events[buf_idx]`（本层自己的槽） |
| A3（根因） | 连贯乱码，~5/6 专家被丢 | `StandardDispatcher` 构造时缓存 `ep=4`，EP-local 重映射把 top-k 专家发到 -1（DWDP 无 a2a combine） | `fused_moe_triton/layer.py:405` `bind_full_expert_weights` 把 `moe_ep_size=1 / local_expert_mapping=None`，由 `dwdp_manager.py:119` 调用 |

> 结论：Category A 在 base main 不需要改动。本轮的所有代码改动都属于 **类别 B
> （DeepSeek-V4 模型侧适配）**——见 §3。

---

## 3. 类别 B：DeepSeek-V4 模型侧适配（本轮在 base main 新增）

base main 的 `deepseek_v2.py` / `deepseek_v4.py` 里**没有任何 `dwdp` 分支**，
所以 V4 走 DWDP 拓扑需要补齐模型侧适配。按"起服 → 首个失败帧 → 修 → 再起服"
的顺序，逐个剥出下面几处，全部用 `dwdp_size > 1` 门控。

### FIX 5.2 — `wo_a` 按 checkpoint 真实 dtype 处理（`deepseek_v4.py`）

**现象（startup / 权重加载）.** 第一次起服在**权重加载**阶段直接抛错：

```
ValueError: SGLANG_OPT_FP8_WO_A_GEMM is enabled but layers.0.attn.wo_a.weight
has dtype torch.bfloat16, expected torch.float8_e4m3fn.
```

服务进程随即退出，连 forward 都没进。这一处与 DWDP 无关，是**能不能起服**层面的
checkpoint 适配（但 DWDP 拓扑必经此路，所以是第一个 blocker）。

**根因.** 全局开关 `_FP8_WO_A_GEMM = SGLANG_OPT_FP8_WO_A_GEMM.get()`（默认
**True**）一旦开启，`MQALayer` 就**无条件**把 `wo_a` 当 FP8 建（走 deep_gemm、
要 `weight_scale_inv`、设 `format_ue8m0`），加载时还有一处 `raise ValueError`
校验 `wo_a` 必须是 `float8_e4m3fn`。但 DeepSeek-V4-Flash-FP8 这个 checkpoint 里
**`wo_a` 偏偏是 BF16**（用 safetensors 头确认：其余投影是 `F8_E4M3`，唯独
`*.attn.wo_a.weight` 是 `BF16`）——无条件按 FP8 处理必然在加载处抛错。

**修复 + 相关代码.** 加一个 `@lru_cache` 的 `_checkpoint_has_fp8_wo_a(model_path)`，
**只读 safetensors 头部元数据**（不加载权重）判断磁盘上的 `*.wo_a.weight` 到底是不是
FP8；非本地路径（HF repo id / URL）保持历史"假定 FP8"返回 `True`：

```python
@functools.lru_cache(maxsize=None)
def _checkpoint_has_fp8_wo_a(model_path: str) -> bool:
    if not os.path.isdir(model_path):
        return True                          # 非本地：保持历史行为
    from safetensors import safe_open
    # 优先读 model.safetensors.index.json 的 weight_map 定位含 .wo_a.weight 的分片，
    # 用 safe_open(...).get_slice(name).get_dtype() != "BF16" 判断；无 index 则遍历 *.safetensors
    ...
```

`MQALayer.__init__` 用它把全局开关收敛成**实例级** `self.wo_a_is_fp8`，并复用已有的
`wo_a_fp8` 形参（dspark 传 `False` 的路径不受影响）：

```python
fp8: bool = _FP8_WO_A_GEMM if wo_a_fp8 is None else wo_a_fp8
# BF16 wo_a（如 DeepSeek-V4-Flash-FP8）：磁盘不是 FP8 就退回 BF16 构造 + 执行
if fp8 and not _checkpoint_has_fp8_wo_a(get_server_args().model_path):
    fp8 = False
self.wo_a_is_fp8 = fp8
```

随后 `wo_a` 的**构造**（`wo_a_quant_config = quant_config if fp8 else None`）、
**forward**（`if self.wo_a_is_fp8:` 走 deep_gemm，否则 BF16 einsum）、
**`_setup_fp8_wo_a_scales`**（`if not attn.wo_a_is_fp8: continue`，BF16 不建 FP8 scale）、
以及**加载校验**（`raise` 条件追加 `and _checkpoint_has_fp8_wo_a(...)`）全部改由
`self.wo_a_is_fp8` / 磁盘真实 dtype 决定，而非全局 `_FP8_WO_A_GEMM` 一刀切。

**定位手段.** 起服日志在权重加载阶段直接 `ValueError`，`grep -F "wo_a.weight has dtype"`
拿到确切文案；对 checkpoint 目录用 safetensors header 逐 shard 看 `wo_a` 的 dtype，
确认它是 BF16、其余是 FP8 → 用"按磁盘真实 dtype 决定"取代"全局开关一刀切"。修好后
该 grep 计数归 0，服务越过权重加载进入 forward。

### FIX 5.1 — 跳过 DP-attention 的 gather/scatter（`deepseek_v4.py`）

**现象（首个 forward / prefill）.** 越过 FIX 5.2 的加载崩溃后，服务能加载权重、
跑完 prewarm，但**第一个真实请求进 forward** 时 DP3 崩溃：

```
File ".../models/deepseek_v4.py", line 2337, in forward
    dp_gather_replicate(input_ids_global, input_ids[:, None], forward_batch)
File ".../layers/dp_attention.py", line 389, in get_dp_local_info
    cumtokens = torch.cumsum(forward_batch.global_num_tokens_gpu, dim=0)
TypeError: cumsum() received an invalid combination of arguments -
  got (NoneType, dim=int), but expected ...
```

`Scheduler hit an exception` 后该 rank 退出。（注意：这发生在服务已打印
readiness 之后的**首个请求**，不是启动期，所以 smoke gate 不看请求就会漏掉。）

**根因.** V4 在 `enable_dp_attention + moe_a2a_backend="none"` 时，会在 MoE 前后做
一对 **DP gather / scatter**：`DeepseekV4Model.forward` 里用 `input_ids_global` 做
一次 `dp_gather_replicate`，`DeepseekV4DecoderLayer` 里用 `_use_tp_moe_gather` 决定
是否 gather hidden states。DWDP 也满足 `attn_dp_size > 1 and moe_a2a_backend.is_none()`，
于是**误入**这条 gather 分支。但 DWDP 强制 `SGLANG_SCHEDULER_SKIP_ALL_GATHER=True`，
调度器**从不填充** `global_num_tokens_gpu`（保持 `None`）——gather 内部
`torch.cumsum(None, ...)` 直接 `TypeError`。即便不崩，DWDP 的 token 也全程留在本
rank，那个"全局 DP buffer"在 DWDP 下无意义。

**修复 + 相关代码.** 两个入口都追加 `and get_server_args().dwdp_size <= 1`，让
DWDP 跳过整套 gather/scatter，直接令 `input_ids_global = input_ids`（token 本就在
本 rank）：

```python
# DeepseekV4DecoderLayer.forward — MoE 前的 hidden-states gather 开关
_use_tp_moe_gather = (
    not _use_cp
    and get_parallel().attn_dp_size > 1
    and get_moe_a2a_backend().is_none()
    and get_server_args().dwdp_size <= 1        # ← DWDP 跳过
)

# DeepseekV4Model.forward — input_ids 的 dp_gather_replicate
if (
    get_parallel().attn_dp_size > 1
    and get_moe_a2a_backend().is_none()
    and get_server_args().dwdp_size <= 1        # ← DWDP 跳过
):
    input_ids_global = torch.empty((get_global_dp_buffer_len(), 1), ...)
    dp_gather_replicate(input_ids_global, input_ids[:, None], forward_batch)
    input_ids_global = input_ids_global.squeeze(-1)
else:
    input_ids_global = input_ids                # DWDP：token 在本 rank
```

> 用 `get_server_args().dwdp_size`（而非旧仓的 `get_parallel().dwdp_size`）——base
> main 的 `ParallelContext` 没有 `dwdp_size` 属性，但周边代码（`communicator.py` /
> `moe/utils.py` / `gpt_oss.py`）统一走 `get_server_args().dwdp_size`，与之对齐。

`input_ids_global` 会继续被透传进 hash 层的 `topk(input_ids=...)`（base main 已在
统一 forward 里做了透传），DWDP 下它等于本地 `input_ids`，语义正确——所以旧仓
FIX 4b（hash 层补 `input_ids`）在 base main 无需单独再做。

**定位手段.** 服务已 READY，但**首个请求**在 `event_loop_overlap → run_batch →
model.forward` 里抛 `cumsum() ... NoneType`；逐帧回溯到 `get_dp_local_info` 读
`forward_batch.global_num_tokens_gpu` 为 `None`，再对照 `_handle_dwdp` 强制的
`SGLANG_SCHEDULER_SKIP_ALL_GATHER=True`（该字段本就不会被填）→ 确认 DWDP 不该进
gather 分支。修好后首个请求正常返回。

<!-- APPEND_ANCHOR_3 -->
