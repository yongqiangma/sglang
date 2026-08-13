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
| 7 | `layers/moe/dwdp/`（6 文件） | A 框架性能 | push 无自旋重设计：发送线程 + 单调计数 + runway 环（见 §7） | **是**（本仓新增） |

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
