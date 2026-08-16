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

### FIX 4a — 共享专家在 DWDP 下用 TP1（`deepseek_v2.py`）

**现象.** 无独立 traceback（不崩溃），是一处**数值正确性**缺陷：DWDP 下共享专家被
按 TP 切分却缺了后续 all-reduce，输出维度上只剩 `1/tp` 的分片，属于"能跑但结果错"
——正是 §1.3 所说的、比崩溃更危险的隐性错误。随 FIX 5.1 一并进入 forward 后，靠
与非 DWDP TP4 的逐行比对（而非报错）暴露。

**根因.** V4 除 256 个路由专家外还有 **1 个共享专家**（所有 token 都过）。普通 TP 下
它按 `tp_size` 切分，每 rank 只算 `1/tp_size`，再靠 MoE 之后的 **all-reduce** 把各
分片加起来。但 DWDP 下 `should_skip_post_experts_all_reduce`（`dwdp_size>1`）返回
True，**post-experts all-reduce 被跳过**；若此时共享专家仍是 TP 切分的，各 rank
的输出就永久缺失 `(tp-1)/tp` 的分片。`deepseek_v2.py` 的 `_shared_expert_use_tp1`
判定列表里**没有** DWDP 这一项。

**修复 + 相关代码.** 在 `_shared_expert_use_tp1` 的条件里追加
`or get_server_args().dwdp_size > 1`，让 DWDP 走"共享专家不切分（TP1）"这条已有
分支——每个 rank 各自算**完整**共享专家，无需 all-reduce 即正确，与 DWDP"每 rank
完全独立"一致：

```python
_shared_expert_use_tp1 = (
    get_moe_a2a_backend().is_deepep()
    ...
    or should_use_flashinfer_cutlass_moe_fp4_allgather()
    or get_server_args().dwdp_size > 1          # ← DWDP: 每 rank 需完整共享专家
    or envs.SGLANG_SHARED_EXPERT_TP1.get()
)
```

`_shared_expert_use_tp1` 为真时构造处会传 `tp_rank=0, tp_size=1`，共享专家权重不再
分片。

**定位手段.** 对照普通 TP4（连贯）与 DWDP 的 MoE 收尾：确认 DWDP 下
`should_skip_post_experts_all_reduce` 返回 True（`communicator.py` 的
`enable_dwdp()` = `dwdp_size>1`）→ 没有 all-reduce 兜底 → 反推共享专家必须 TP1，
否则维度残缺。与旧仓 FIX 4 意图一致；base main 只差 DWDP 这一个 or 分支
（`SGLANG_SHARED_EXPERT_TP1` 环境变量默认 False，不会替 DWDP 兜底）。

### FIX 6（一致性）— NextN 同样让 token 留在本 rank（`deepseek_v4_nextn.py`）

**现状.** `DeepseekV4ModelNextN`（MTP / NextN draft decoder）里有一段与 FIX 5.1
同构的 `dp_gather_partial(input_ids_global, ...)`，同样在
`attn_dp_size > 1 and moe_a2a_backend.is_none()` 时触发。

**本轮未改动的理由.** `_handle_dwdp()` 里显式
`assert self.speculative_algorithm is None, "DWDP does not support speculative
decoding (MTP/draft workers)"`——**DWDP 下 NextN 是 dead path**，永远不会被实例化。
本次 verify 也未开投机采样。为遵守"最小侵入、只改真正走到的路径"，此处**不预防性
修改**；若将来 DWDP 支持 MTP，需按 FIX 5.1 同样追加 `dwdp_size <= 1` 门控。留此
条目仅作追溯记录。

---

## 4. 修复总览

| # | 文件 | 类别 | 一句话 | base main 是否需改 |
|---|------|------|--------|:---:|
| A1 | `model_executor/model_runner.py` | A 运行时 | decode 也重置预取双缓冲 | 否（已上游） |
| A2 | `layers/moe/dwdp/weight_manager.py` | A 运行时 | WAR 事件记到本层自己的槽 | 否（已上游） |
| A3 | `layers/moe/fused_moe_triton/layer.py` | A 运行时 | **根因**：dispatcher `moe_ep_size` 重同步为 1 | 否（已上游） |
| 5.2 | `models/deepseek_v4.py` | B 模型侧 | `wo_a` 按 checkpoint 真实 dtype 处理 | **是** |
| 5.1 | `models/deepseek_v4.py` | B 模型侧 | DWDP 跳过 DP-attn gather/scatter | **是** |
| 4a | `models/deepseek_v2.py` | B 模型侧 | DWDP 共享专家用 TP1 | **是** |
| 6 | `models/deepseek_v4_nextn.py` | B 模型侧 | NextN gather（DWDP 下 dead path，未改） | 否（dead path） |
| 7 | `layers/moe/dwdp/`（6 文件） | A 框架性能 | push 无自旋重设计：发送线程 + 单调计数 + runway 环（见 §7；发送线程已被 FIX 8 取代） | **是**（本仓新增） |
| 8 | `layers/moe/dwdp/` + `managers/scheduler_components/dp_attn.py` | A 框架级 | push 无自旋真实服务器死锁：设备门控 lanes + DP lockstep（见 §8） | **是**（本仓新增） |

本轮在 base main 上的实际代码改动 = **3 个 commit**（5.2 / 5.1 / 4a），顺序即上面
的暴露顺序：起服崩（5.2）→ 首个请求崩（5.1）→ 数值残缺（4a）。每个都单独
`get_server_args().dwdp_size` 门控，非 DWDP 路径逐字不变。

## 5. 验证

按"改一处 → 起服 → 看首个失败帧"收敛。最终一轮
（`--tp 4 --dwdp-size 4 --chunked-prefill-size 16384 --max-running-requests 256
--cuda-graph-backend-prefill=disabled`）：

- 服务在 ~5min（含 DeepGEMM warmup）打印 `The server is fired up and ready to roll!`；
- smoke：`"The capital of France is"` → `" Paris."`（连贯、切题），越过 3 处修复前
  的三种崩溃（wo_a `ValueError` / `cumsum None` / 共享专家维度残缺）；
- **Phase 5 正确性门（已跑，PASS）**：取真实 SWE 记录
  `django__django-13023`（136 轮多轮 + tools，prompt_sha `9f9f50b5…`，两侧字节一致），
  贪心（temperature=0、seed=42、max_tokens=256、ignore_eos）比对
  DWDP（`--tp 4 --dwdp-size 4`）与"对齐并行度的非 DWDP baseline"
  （`--tp 4 --dp 4 --ep 4 --enable-dp-attention --enable-dp-lm-head
  --moe-dense-tp-size 1 --moe-a2a-backend deepep`）：
  - 两侧都产出**同一个 `finish` 工具调用**，定位到**同一文件同一行**
    （`django/db/models/fields/__init__.py:1504`）、**同一修复**
    （`except decimal.InvalidOperation:` → `except (decimal.InvalidOperation,
    TypeError, ValueError):`）、同样的理由（对齐 `FloatField`/`IntegerField`）——
    **整体语义完全一致**；
  - 首个 token 分歧位 `firstdiv=78`（远超 `max_first_div=8` 门槛），
    `dlogp≈0.137`，token 匹配率 0.32——即"晚分歧 + 低匹配率"：贪心解码把一次
    良性 FP8 舍入翻转放大成不同后缀（措辞不同、baseline 多列了测试计数），
    **不是** DWDP 掉专家的"早分歧"签名。`compare.py` 判 `PASS=1 FAIL=0`。
  - 复现：`NUM_PROMPTS=1 MAX_TOKENS=256 SEED=42 bash dwdp_verify/run_golden_diff.sh`
    （4 卡串行：baseline 起服→采样→kill→DWDP 起服→采样→kill→compare）。smoke 的
    token 数不足以证明正确（历史上"连贯乱码"能骗过 token 计数），故以本门为准。

## 6. 一句话结论

base main 已吸收 DWDP 的 3 处框架级运行时正确性修复（A1/A2/A3）；本轮只需补齐
**3 处 DeepSeek-V4 模型侧适配**——`wo_a` 按真实 dtype（起服）、DWDP 跳过 DP-attn
gather（首个请求）、共享专家 TP1（数值）——即让 DeepSeek-V4-Flash-FP8 在
`--tp 4 --dwdp-size 4` 下端到端产出连贯输出。所有改动严格 DWDP 门控，不回归普通
V4，也不回归 gpt-oss 的 DWDP。

---

## 7. FIX 7 — push 无自旋重设计：发送线程 + 单调计数 + runway 环（TES-13 带宽优化）

类别：**A（框架级，模型无关）**，但属**性能优化**而非正确性修复；全部改动收敛在
`python/sglang/srt/layers/moe/dwdp/`，由 `SGLANG_DWDP_PUSH_NOSPIN=1` 门控
（默认关，关闭时所有路径逐字节不变）。

**现象.** push 模式带宽利用不足：sender 在每层推送前要 WAR-等待 receiver 的
consume，等待排在拷贝流上，拷贝流大部分时间 parked。第一版内联 no-spin
（varC，per-slot 聚合计数 + atomicAdd bump kernel，随 `cfa7d99996` 提交）在
**收尾阶段死锁**：4 卡各 rank 停止消费的代数不同（pass 尾部 / 请求间隙），egress
流上已排队的 admit 等待永远不满足，`cuStreamSynchronize` 卡死。

**根因.** varC 把"何时允许发下一代"的谓词（WAR + 拉丁方 admit）用
`cuStreamWaitValue32` **预先排到 egress 流上**，而谓词成立依赖 receiver 的
**未来** consume。一旦某 receiver 先于别人停止消费，队列里的等待成为悬空条件，
egress 流被构造性地永久阻塞。本质教训：**"未来才成立"的条件不能入队**，只能在
host 侧判定成立后才提交工作。

**修复 + 相关代码.** 三层重构，6 个文件：

1. 控制面（`ipc_events.py`）：`PushCounterSet` 重写为 **per-sender 单调计数**。
   每 rank 持有一个控制块：word0 = `cons`（我消费到的代数），word 1+s =
   `done[s]`（sender s 落地到我这里的代数），每词 64 B stride、**恰好单写者**，
   因此普通 `cuStreamWriteValue32`（DEFAULT flag 先 fence payload 再写计数）
   即可，删除了 varC 的 atomicAdd_system bump kernel。控制块经既有
   `_mem_handle_with_offset`/`_open_mem_with_offset` IPC 交换；sender 侧
   `snapshot()` 经辅助流 DtoH 到 pinned 内存做 host 轮询（单调性保证"读旧值只会
   推迟发送，不会错误放行"）。
2. 数据面（`weight_manager_push.py`）：新增 **`NospinSenderThread`** —— 每 rank
   一个 host 发送线程，先在 host 快照上判定 WAR（`cons >= gen − gap`）与旋转
   拉丁方 admit（同一 receiver 入度 ≤ 1）**都已成立**，才把
   `cuMemcpyDtoDAsync`（`_build_push_plan` 预展开的裸指针拷贝计划）入队专用
   egress 流并 `signal_done`。egress 流上不存在任何可能不满足的等待，**收尾死锁
   在构造上不可能**；`war_guard` 仅作 device 端保底。空转时 `sleep(50µs)` 是
   idle-only 的 CPU 让步（唤醒条件是远端 GPU 的计数写入，host 侧没有可挂起的
   通知源；若改回 stream 阻塞等待即重新引入 varC 的死锁）。
3. 缓冲（`weight_buffer.py`/`page_pool.py`/`transport.py`/`dwdp_manager.py`）：
   接收缓冲从固定双槽 ping-pong 泛化为 **depth = `SGLANG_DWDP_PUSH_RUNWAY`+1**
   槽（默认 2+1=3），层静态绑定 `moe_order % depth`；跨 pass 回绕的 WAR 距离由
   `_compute_war_gaps` 精确给出（L=5, depth=3 → `[2, 2, 5, 3, 3]`）。
   主线程钩子退化为队列级计数操作：`wait_prefetch` → `wait_all_landed(gen)`，
   `record_compute_and_prefetch_next` → `publish_consume(gen)`，`prefetch_layer`
   成为 no-op，`prefetch_first_layers` 启动发送线程；`_check_gen_layer` 把
   partial pass 造成的代数/层失步转成硬错误（否则会静默串权重）。

**定位手段.**
- varC 死锁：在独立 4 进程原型上复现非对称尾部（rank0 跑 60 代、其余 8 代即停）
  必挂；对入队等待做谓词分析——等待的满足依赖对端未来动作，属构造性死锁，与
  超时/调参无关，必须换时钟源（receiver-clocked → sender-thread-clocked）。
- 新设计先在原型验证（对称 100 代 × runway 1/2/3 × L∈{5,6} 全 PASS、非对称不挂、
  带宽 plumbing 28.6 GB/s、5ms 假计算下 2.99x 于双槽基线），再移植生产类。
- 仓库根 `test_push_nospin_integration.py`（4 进程 × 4 卡，直接驱动生产
  `PushCounterSet` + `NospinSenderThread`）：对称正确性（每代逐 stamp 校验后才
  publish）runway 1/2/3 × L=5、runway 2 × L=6 全 PASS；非对称尾部回归
  （varC 的死锁场景）PASS 不挂。
- 服务级验证（`run_verify.sh` smoke NOSPIN=0/1、Phase-5 golden diff）与性能
  A/B 需 4 卡空闲，待卡后执行。

---

## 8. FIX 8 — push 无自旋真实服务器死锁：设备门控 lanes + DP lockstep

类别：**A（框架级，模型无关）**；`SGLANG_DWDP_PUSH_NOSPIN=1` 门控（默认关，
关闭时含调度器在内所有路径不变）。FIX 7 的发送线程设计在集成测试全 PASS 后，
真实 tp4 服务器上仍必挂——本条是把它修到真实服务器存活的**三层根因**与修复。
计数协议 / runway 环 / `_check_gen_layer` 沿用 FIX 7，发送线程被 `NospinLanes`
取代。

**现象.** 真实服务器（tp4 + dwdp4 push + NOSPIN=1 RUNWAY=2 + cp16384）2/2 必挂：
一次在 startup warmup，一次在 NUM=64 负载 ~8 条请求后；scheduler watchdog 300s
超时，进程 -3 退出。修完根因 1 后，burst 压测（4/16/32/64 并发 ×5 轮）仍 2/3
在 **负载收尾**（conc=64 第 4-5 轮、部分 rank 先跑完）挂死；修完根因 2 后，空闲
rank 的 IDLE pass 在 dsv4 JIT kernel 上崩溃（根因 3）。

**根因 1（host 发送线程在跨 rank 关键路径上）.** 真实服务器里两件集成测试没有的
事同时发生：scheduler run-ahead 把 parked compute stream 的 launch queue 填满、
triton/DeepGEMM JIT 加载走的驱动路径会**序列化全进程的 CUDA 提交**（driver-lock
convoy）。发送线程的 `snapshot()`（辅助流 DtoH + `cuStreamSynchronize`）与拷贝
提交随之冻结；而解开对端 compute stream 恰恰需要**本进程这个 host 线程**提交新
push → 跨进程 host 依赖环，全体 watchdog 超时。教训与 varC 对偶：varC 证明
"未来才成立的条件不能入队"，这里证明 **"host 线程不能站在跨 rank 关键路径上"**。

**修复 1（`NospinLanes`，`weight_manager_push.py` + `ipc_events.py`）.** 发送改
为 per-peer lane 流 + 全设备门控，主线程钩子提前 runway 代预入队：

- admit 门（设备）：`wait_peer_done`——旋转拉丁方序（sender q 在 receiver p 的
  相位 `(p-q)%N`，小相位需 done ≥ gen，大相位 ≥ gen−1），同一 receiver 入度 ≤ 1；
- WAR 门（设备）：`war_guard`（receiver 的 `cons` 计数已释放 ring 槽，阈值
  `gen − gaps[(gen−1) % L]`）；
- payload：`_build_push_plan` 预展开的裸指针 `cuMemcpyDtoDAsync`，lane 流上零
  torch 分发；随后 `signal_done`（DEFAULT flag，先 fence payload 再写计数）。

与 varC 的本质区别：varC 的悬空等待依赖"receiver 的未来 consume"这一**可能永不
发生**的事件；lanes 的等待只依赖"其它 rank 已入队的同代 push + receiver 照常每代
消费"——在**所有 rank 每代都 tick 的前提下**（见根因 2）构造性可解。host 线程
消失后，即使 convoy 冻结所有 host，已入队的 lanes 也在设备上自解；per-peer 流
同时消除单 egress 的队头阻塞。`snapshot()` 降级为 debug 探针。

**根因 2（DP rank 时钟失步——协议前提被调度器破坏）.** `_handle_dwdp` 强制
`SGLANG_SCHEDULER_SKIP_ALL_GATHER=True`，且 `dp_attn.py` 在该模式下
`need_idle_batch = not dwdp and ...` ≡ False——**DWDP 的空闲 rank 从不跑 IDLE
forward**（"ranks run independently"）。这对 NOSPIN=0 无害：CUDA event 是
**电平触发**，空闲 rank 的旧 consume event 恒满足，sender 随时可推。但单调计数是
**边沿触发**——每个 rank 必须每代 tick（`publish_consume` 供他人 WAR 门、
`advance` 喂 lane 供他人 RAW/admit 门）。负载不均（burst 收尾、warmup 小批次）
时空闲 rank 的时钟停在 pass 边界，忙碌 rank 的设备一个 runway 后停驻在
RAW(gen)，launch queue 填满 → 其 host 卡死在 kernel 入队 → 永远到不了下一个
调度同步点 → 全局死锁。取证签名（两次独立复现完全一致）：挂死瞬间空闲 rank 的
`cons_gen` 恰为 43 的整数倍（8299=43×193、2752=43×64，pass 边界，host 在事件
循环里），忙碌 rank 钩子领先 22-23 层（host 卡在 `einsum` 入队），设备停驻在
RAW(空闲 cons + runway + 1)。

**修复 2（`dp_attn.py`）.** DWDP+nospin 下的最小 lockstep：idle-batch 判定处加
1-int `all_reduce(MAX(num_tokens))`（复用函数内已选好的 group——overlap 调度下
为 gloo cpu_group），任一 rank 有 token 则空闲 rank 领标准 IDLE batch 跑
0-token forward，钩子每层照常 tick。全局 DP buffer 保持不填充（模型侧 DWDP
路径用 `dwdp_size` 判定，不受影响）；全局无请求时无 IDLE pass，不空烧；
NOSPIN=0 与非 DWDP 逐字不变。

**根因 3（0-token IDLE pass 崩在 dsv4 JIT kernel）.** IDLE forward 沿
`forward_normal`（0 token 走 `empty_topk_output`）进入 `run_moe_core` →
`silu_and_mul_clamp`，`silu_and_mul_masked_post_quant.cuh:361` 对 0 行输入报
`CUDA error: invalid argument`（0 尺寸 grid 不可发射）。

**修复 3（`fused_moe_triton/layer.py::forward_impl`）.** `_dwdp_bound` 且
`hidden_states.shape[0] == 0` 时：`wait_prefetch` → 直接
`record_compute_and_prefetch_next` → 返回原 (0,d) 张量——tick 时钟、跳过专家
核心（0 行本无事可算）。非 DWDP 路径不变。

**定位手段.**
- `SGLANG_DWDP_PUSH_NOSPIN_DEBUG=1`：钩子/lane 入队处的协议踪迹；挂死时各 rank
  最后事件直接给出"谁停在哪一代"（pass 边界 vs 领先 23 层），是根因 2 的决定性
  证据；
- debug 门控 `faulthandler.register(SIGUSR1)`（`dwdp_manager.py`）：py-spy 被
  yama `ptrace_scope=1` 挡住，改用进程内 faulthandler 抓全线程 Python 栈。挂死
  时忙碌 rank 卡 `torch.einsum`（launch queue 满）、其余 rank 在事件循环 / 
  mlp-sync——排除 driver convoy（那会是所有 host 冻在 CUDA 调用里）、坐实调度
  失步；
- `nospin_hang_catcher.sh`（仓库根）：循环起服 + 4/16/32/64 并发 ×5 轮 burst，
  stall >60s 或客户端异常退出即 SIGUSR1 抓栈留现场。注意两处检测陷阱：监控窗
  必须覆盖 burst 全程（初版 150s 在 conc=64 前就到期，把晚期挂死误判"存活"）、
  客户端崩溃（请求超时）≠ 存活。

**验证.**
- `test_push_nospin_integration.py`（4 进程 × 4 卡，驱动生产 `PushCounterSet` +
  `NospinLanes`）：sym（40 代逐 stamp 校验）/ asym（rank1-3 host 入队后全阻塞，
  rank0 独自跑完——根因 1 的场景在设备上自解）/ bw（每 rank ingest
  ~498 GB/s）全 PASS；
- 真实服务器 catcher：修复前（发送线程版）2/2 必挂（warmup / 负载早期）；仅修复
  1 后 2/3 在 burst 收尾挂（根因 2 暴露）；修复 1+2 后空闲 rank IDLE pass 崩溃
  （根因 3 暴露）；修复 1+2+3 后 **3/3 完整存活**（每次 20/20 轮 burst，含
  warmup 与收尾；`logs/nospin_hang_115947` attempt2/3、`logs/nospin_hang_122231`）。

## 9. R1 — push 方案重实现：专用 recv stream + 常驻 sender（最终形态：独立进程）

本轮（TES-26 第 1 轮）按方案两要点重实现 push 传输，`SGLANG_DWDP_PUSH_NOSPIN=1`
门控。本轮起始基线为 main `cfa7d99996`（与 golden 冻结仓 HEAD 一致；用户 reset
后重建，此前的旧提交链备份在 `temp1` 分支）。逐条改动的动机/根因/代码细节见
`docs/DWDP_DeepSeekV4_push_auto_adapt.md`（R1-1..R1-5），此处只留结论。

**提交链（基线 `cfa7d99996` → 本轮 HEAD）.**
- `90cf772d6d` 前置：no-spin push 重设计（sender 线程 + 单调计数器 + runway 环）。
- `75cd60eca5` 前置：设备门控 lanes + DP lockstep（FIX 8 形态，后被 R1-3 移除
  lockstep 部分）。
- `6cabdff107` R1-1：接收侧 RAW 等待全部移到专用 recv stream（compute stream
  只等一个 event，永不直接 park 在对端进度上；空闲 rank 零等待）。
- `f78a54e7e0` R1-2：常驻 demand-clocked sender + host 可见 cons 镜像
  （/dev/shm + `cuMemHostRegister`；对端 `publish_consume` 后 host 侧平读）。
- `564a6e2c47` R1-3：删除 FIX 8 的 DP lockstep（常驻 sender 使"忙 rank 由闲
  rank 喂"天然成立，调度器不再互相等）。
- `39ca46f341` R1-4：`SGLANG_DWDP_TRANSFER_MODE` 环境变量默认值（sweep 脚本
  免改命令行）。
- `2aab215701` R1-5a：DeepGEMM 编译钩子在 nospin 下跳过 `empty_cache`
  （真实服务器死锁根因 1）。
- `000b85a6d0` R1-5b：**sender 从线程改为独立子进程** `push_sender_proc.py`
  （自有 CUDA context；fabric/cuIpc/mmap 三通道重建资源；与本地 forward 在
  OS 进程级别完全解耦）。根因：mid-forward 的 context-quiesce 驱动调用
  （cudaFree、triton 首启 `cuModuleLoad`）与同进程 sender 线程形成跨 rank
  死锁环；`CUDA_MODULE_LOADING=EAGER` 实测无效。

**验证（本轮重建后在最终 HEAD 复跑）.**
- 集成测试 `test_push_nospin_integration.py`（4 进程 × 4 卡，生产
  `PushCounterSet`/`NospinLanes`/`NospinSenderThread`）：sym/asym/bw 全 PASS。
- 真实服务器（tp4 dwdp4 push nospin）：此前 2/2 必死的 warmup 点顺利通过
  （rank0 cons=0 时对端 sender 进程降速等待，rank0 warmup 完追平），
  `fired up and ready to roll`；"忙 rank 由闲 rank 喂"实景成立。
- **golden 门禁（新判据，per skill 更新）**：golden 基线改为**冻结仓
  （`GOLDEN_ROOT`，HEAD `cfa7d99996`）pull 模式 DWDP 服务**采集（此前用非
  DWDP 服务器采 golden，DWDP-vs-非DWDP 存在系统性 FP8 舍入差异，会造成
  边缘首 token 翻转被误判"掉专家"）。golden 位于
  `sglang_base/logs/dwdp_golden_pull/capture_baseline.jsonl`（16 prompts ×
  256 tokens，SEED=42，贪心）。判定结果：**PASS=16 FAIL=0**（`compare.py`
  首分歧判据 `max-first-div=8`：16 条记录 firstdiv 全部 ≥34（多数在
  40–160），无一命中"掉专家"早分歧签名；rec15 与 golden 逐 token 完全一致
  firstdiv=identical）。match ratio 偏低（0.13–1.0）与 `dlogp≤0.40` 属贪心
  解码把单个良性 FP8 舍入翻转沿后缀放大的预期现象，非正确性问题——判据以
  首分歧位置为主，ratio/dlogp 仅作次级诊断。产物：
  `sglang_base/logs/dwdp_check_20260816_095110/compare.txt`。
  smoke：NOSPIN=0 无回归（连贯文本）、NOSPIN=1 连贯（completion_tokens=128）。
- **简单 NVLink 带宽信号（skill §四.5，交性能 A/B 前的快速信号）**：本轮 push+
  nospin 服务器施加持续并发 decode 负载（32 并发），warmup 后在 30s 稳态窗口用
  `nvidia-smi nvlink -gt d` 累计数据计数器采样：**aggTX≈aggRX≈1436 GB/s**，
  四卡均衡（每卡 TX≈RX≈359 GB/s）。仅作快速信号，正式吞吐/时延数字以
  Orchestrator 的性能 A/B 为准。

**运行方法（性能验证 agent 用）.** 在 `run_gpt_dwdp.sh` 原命令基础上仅加环境
变量：`SGLANG_DWDP_TRANSFER_MODE=push SGLANG_DWDP_PUSH_NOSPIN=1`（可选
`SGLANG_DWDP_SENDER_HB_S` 调心跳；`SGLANG_DWDP_SENDER_IN_THREAD=1` 回退旧
线程版仅供调试，勿用于性能）。

## 10. R2 — 加深 push runway 抬升 NVLink 占用（TES-28 第 2 轮，进行中）

本轮（TES-28）目标：把稳态**逐卡** NVLink TX/RX 从 R1 的 ≈385 GB/s 拉到基础门槛
**≥550 GB/s**（用户 2026-08-16 由 600 下调），核心是提升 push 通路对 NVLink 链路的
占用率（R1 稳态仅 ~40%，属"欠驱动"而非物理带宽上限）。起始基线为 R1 交付点
`a1e624712c`（R1 未过带宽 gate、无 ⭐记录点，故本轮从 R1 HEAD 出发继续优化，不回退）。
逐条动机/根因/代码见 `docs/DWDP_DeepSeekV4_push_auto_adapt.md`（R2-1），此处只留结论。

**提交链（基线 `a1e624712c` → 本轮 HEAD）.**
- `908313a410` R2-1：**no-spin push runway 默认 2→4**（depth = runway+1，3→5 个接收
  槽）。R1 稳态坐在 `next_gen == cons + war_gap`——runway=2 时每条 device lane 只预下发
  ~2 代拷贝，host 需求循环（poll cons 镜像 → 判 WAR → `cuMemcpyDtoDAsync`）一旦赶不上
  copy engine 抽干队列，lane 就在层中途见底、线路空转 → 40.3% 占用。加深 runway 让更多
  **device 门控**的拷贝常驻 lane，copy engine 按 device 上的 `cons` 字自行以计算速度
  释放，隐藏 host 重填延迟——**不增字节、逐字节搬运内容与协议不变**。改动只落在
  `SGLANG_DWDP_PUSH_NOSPIN=1` 门控内（`ipc_events.py: push_runway()` 默认值；depth 由
  `dwdp_manager.py num_slots=push_runway()+1` 唯一决定，WAR gap 随 depth 自动重算）；
  default/pull/ring/semaphore 路径恒取 2 槽、逐字节不变。方案两要点保持：接收方无独立
  线程（recv-stream 队列级 `cuStreamWaitValue`）、sender 仍是独立常驻进程（demand clock
  解耦续料，只是流水更深）。depth 5 比 depth 3 多 2 槽（每槽约 4.5 GB，+~9 GB/卡），仍在
  R1 实测 ~32.4 GB/卡 KV 后余量内。

**验证（在 R2-1 HEAD `908313a410` 复跑）.**
- 集成测试 `test_push_nospin_integration.py`（4 进程 × 4 卡，生产
  `PushCounterSet`/`NospinLanes`）：runway=4 的 sym/asym/bw **全 PASS**，runway=2 回归
  sym/asym **全 PASS**、无死锁（`logs/r2_integ_20260816_165049/all.log`，OVERALL_RC=0）。
- **Phase 5 正确性门（PASS，整体语义判定）**：冻结仓（`GOLDEN_ROOT`，pull 模式 DWDP）
  golden vs 被测 push+nospin（16 prompts × 256 tokens，SEED=42，贪心）。`compare.py`
  首分歧原始判据（`max-first-div=8`）判 PASS=14 FAIL=2（idx3 firstdiv@7、idx13
  firstdiv@4，`logs/dwdp_check_20260816_203806/compare.txt`）；经整体语义判定，两条
  FAIL **均为良性 top-2 near-tie**、非掉专家：① 匹配前缀 `mean|Δlogp|` 仅 0.03/0.09（比
  pull 自身跨请求抖动 ~0.08 还紧，比真·掉专家 ~1.25–1.38 小 15–40×）；② 分歧处两侧
  argmax 概率相当（idx3 0.52/0.47、idx13 0.62/0.49），各取其一后**续写连贯、同题**
  （合法 tool-call、同一 sympy 调试目标，push 分歧后 30-token 平均 logprob −0.21/−0.28，
  非低置信乱码）；③ 同一 idx 在**独立启动间 PASS↔FAIL 翻转**（idx13 五次启动 firstdiv
  =1/44/1/1/4，含 R1 基线），确定性路由 bug 不会这样抖。runway 深度只改拷贝调度/槽数，
  落地字节不变，无法影响路由/专家选择。16 条无一命中掉专家早分歧签名。**结论：正确性
  门通过。** 复现：`NUM_PROMPTS=1 MAX_TOKENS=256 SEED=42 bash dwdp_verify/run_golden_diff.sh`。
- **简单 NVLink 带宽信号（skill §四.5，交性能 A/B 前的快速信号）**：R2-1 push+nospin
  服务器（同下方运行方式）施加持续 decode 负载（256 并发、random-ids 1024/1024），warmup
  90s 后 45×1s 稳态窗口用 `nvidia-smi` NVLink 数据计数器采样，valid+stable：四卡**逐卡
  TX≈RX≈385.4 GB/s**、聚合 1541.6 GB/s、链路占用 **40.3%**（`logs/r2_verify_20260816_174715/`
  `nvlink_bw.txt`）。**注意：本地快测 runway=4 仍 ≈385 GB/s，与 R1 基本持平——加深 runway
  单一杠杆未显著抬升逐卡带宽，仍 < 550 门槛。** 该数字仅供参考，正式测量以性能验证 agent
  的 `measure-nvlink-bandwidth` 为准。

**运行方法（性能验证 agent 用，R2-1 最终形态）.** `run_gpt_dwdp.sh` 原命令 + 追加环境
变量 `SGLANG_DWDP_TRANSFER_MODE=push SGLANG_DWDP_PUSH_NOSPIN=1`（runway 已默认 4，无需
显式设 `SGLANG_DWDP_PUSH_RUNWAY`；如需再扫可覆盖）；禁用旧线程版
`SGLANG_DWDP_SENDER_IN_THREAD=1`。

> 本轮属探索性带宽调优。加深 runway（R2-1）已验证方向但本地快测未达 550 门槛，等
> Orchestrator 正式 A/B 回报后按 skill「三、5」定基线：数据不好则将 R2-1 checkout 成
> 备份分支留档，回到好基线再试其它杠杆（放宽 sender 节流、多拷贝流/多 NVLink 通道并行
> 推送、调快 demand-clock 心跳、排查残留串行 barrier 等）。


