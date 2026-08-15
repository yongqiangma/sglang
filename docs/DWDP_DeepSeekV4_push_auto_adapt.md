# DWDP push 自动适配记录（dwdp push 方案落地，逐修复一条）

> 本文件按 skill `adapt-deepseek-v4-dwdp` 的纪律记录 push 路径的每一次修复：
> 现象 / 根因（或方案差距）/ 修复+相关代码 / 定位手段，一条对应一个 commit。
> 背景与历史（FIX 7 发送线程、FIX 8 设备门控 lanes + DP lockstep）见
> `DWDP_DeepSeekV4_适配总结.md` §7/§8。本轮（第 1 轮）按用户给定的
> **dwdp push 方案**重构：
>
> - **receiver 侧不用独立线程**：在专用 recv stream 上用 `cuStreamWaitValue`
>   队列级等待收齐 N-1 份分片，不在计算流上等；
> - **sender 侧独立成常驻线程**：跟随各 peer receiver 发布的 **cons 需求时钟**
>   持续续料，与本卡 forward 进度完全解耦（推的是建链时加载的常量 home shard，
>   任何时刻都能拷）。

---

## R1-1 — receiver RAW 等待移到专用 recv stream（方案要点①）

**现象 / 方案差距.** FIX 8 的实现把 receiver 的 RAW 等待
（`wait_all_landed` 的 N-1 个 `cuStreamWaitValue32` 包）直接排进
**计算流**。计算流是唯一的 in-order 队列：调度器 run-ahead 已经入队的后续
工作（下一批的 attention、非依赖 kernel）全部被 memop 包挡住；数据未到时
计算流从队头就 park，这正是方案指出的"在计算流上等会 block 计算的执行"。

**修复 + 相关代码（`weight_manager_push.py`）.** no-spin 路径新增
`self._recv_stream`（专用 recv stream）+ 复用一个 `torch.cuda.Event`：

```python
# wait_prefetch (nospin)
counters.wait_all_landed(recv_gen, self._recv_stream)  # 队列级等待 park 在 recv 流
self._recv_ready_ev.record(self._recv_stream)
compute_stream.wait_event(self._recv_ready_ev)          # 计算流只带一个事件依赖
```

队列级等待全部 park 在 recv 流上；计算流在**恰好需要数据的 MoE 点**上只带
一个轻量事件依赖。事件复用安全性：record/wait 由同一 host 线程逐代成对下发，
每个 wait 捕获的都是自己那次 record 的状态（`cuStreamWaitEvent` 入队时快照）。
receiver 侧无独立线程（方案要点①的另一半）：空闲 rank 不跑 forward 就不调
`wait_prefetch`，天然不产生等待。

**定位手段.** 对照方案原文与 FIX 8 代码：`wait_prefetch` 里
`wait_all_landed(gen, compute_stream)` 直接命中"在计算流上等"的反模式；
改后由集成测试 + smoke + golden diff 验证行为不变、语义正确。

---

## R1-2 — sender 常驻线程 + host 可见 cons 镜像（方案要点②）

**现象 / 方案差距.** FIX 8 把发送做成 hook 驱动：`prefetch_first_layers`
预铺 runway，`record_compute_and_prefetch_next` 每消费一代
`lanes.advance(cons+runway)` 续料。发送与**本卡 forward 进度**耦合——本卡
不跑 forward 就不给 peer 续料，这正是 FIX 8 尾部饥饿死锁的根源（当时靠
DP lockstep 强制空闲 rank 跑 IDLE pass 才绕开）。方案要求 sender 独立成
常驻线程、跟随 **peer 的 cons 需求时钟**续料、与本地 forward 完全解耦。

**为什么 FIX 7 的发送线程死锁而这次不会.** FIX 7 线程用阻塞的
`snapshot()`（DtoH + `cuStreamSynchronize`）轮询进度，在 triton/DeepGEMM
JIT 的 driver-lock convoy 下整线程冻结，而解冻 peer 的计算又依赖该线程
提交新 push → 跨进程 host 依赖环。本次的两个关键差异：

1. **轮询零 driver 调用**：每 rank 在 `/dev/shm` 建 4 KiB 文件 mmap +
   `cuMemHostRegister`（`ipc_events.py`）；`publish_consume` 在设备字写入后
   追加一条 4 字节 `cuMemcpyDtoHAsync` 流序更新本 rank 镜像；peer 的发送
   线程用 `peer_cons_host()`（纯 CPU load，`np.frombuffer` 视图）读需求
   时钟。镜像滞后只会**晚发**，单调计数器保证永不超发。
2. **host 步调保证 WAR 先满足再入队**：`advance_demand(peer, cons)` 只在
   `cons >= gen - gap[(gen-1)%L]` 时入队第 gen 代，设备侧 war_guard 等的
   值在入队时已为真（Latin-square admit 门保持为兜底）。线程里只剩
   enqueue-only 提交，convoy 最多延迟续料 runway 代，不会成环。

**修复 + 相关代码.**
- `ipc_events.py`：`PushCounterSet` 建立/交换 cons 镜像（`_exchange` 里
  all_gather `mirror_path`，peer 只读 mmap）；`publish_consume` 双写
  （设备字 + DtoH 镜像）；新增 `peer_cons_host()`；`release()` 反注册并
  unlink 镜像文件。
- `weight_manager_push.py`：`NospinLanes.advance(upto)` →
  `advance_demand(peer, cons, limit)`（demand 步调 + 可选 `max_gen` 供
  测试收敛）+ `peers`/`quiesced()`；新增 **`NospinSenderThread`**
  （daemon，`set_device` 后循环轮询各 peer 镜像并 `advance_demand`，无进展
  时 `sleep(50µs)`，`stop()` 置事件 + join）；管理器 ctor 建 lanes 后即启动
  线程（cons=0 时首 runway 代阈值 ≤0，线程自引导，无需预铺）；
  `prefetch_first_layers`（nospin）变 no-op；
  `record_compute_and_prefetch_next`（nospin）只剩 `publish_consume`；
  `release()` 先停线程再拆 counters/buffer。
- `test_push_nospin_integration.py`：改为线程模型——receiver 循环只
  consume+publish；`--asym` 下 rank1..3 主线程阻塞在 barrier 时其发送线程
  必须持续给 rank0 续料（原来是主线程预入队后阻塞）；收尾排水序列：
  `publish_consume(gens)` → compute sync → barrier → 等 `quiesced()` →
  barrier → `torch.cuda.synchronize()` → barrier → `sender.stop()`。

**验证.** 4 GPU 集成测试三模式全过：`sym` PASS（40 代逐 stamp 校验）、
`--asym` PASS（rank0 收满 40 代，peer 主线程阻塞在第 8 代——证明续料完全
由发送线程按需求时钟驱动）、`--bw` PASS（每 rank ingest ~490 GB/s）。

**定位手段.** 方案原文 vs 代码走查（发送与 forward 耦合点：两处
`lanes.advance` 调用）；FIX 7/FIX 8 根因记录（适配总结 §7/§8）推导出
"轮询必须零 driver 调用"的约束，进而选定 /dev/shm 镜像方案。

---

## R1-3 — 移除 FIX 8 的 DP lockstep（发送线程使其失去存在必要）

**现象 / 方案差距.** FIX 8 为绕开尾部饥饿死锁，在
`dp_attn.py::prepare_mlp_sync_batch_raw` 里给 push+nospin 加了 DP
lockstep：每步 1-int all_reduce `busy_flag`，只要有 rank 忙，空闲 rank
就被迫跑 IDLE pass 来"替发送打点"。这与方案的"空闲 rank 不作为接收者、
不产生任何等待"相悖，还引入每步一次跨 rank 集合通信和无谓的 IDLE 前向。

**修复 + 相关代码（`dp_attn.py`）.** 删除 `_dwdp_push_nospin_enabled()`
辅助函数与 lockstep 分支，恢复 `need_idle_batch = not dwdp and dp_size > 1`。
根因已在 R1-2 消除：续料由常驻发送线程按 peer 的 cons 需求时钟驱动，与本
rank 是否跑 forward 无关——空闲 rank 的发送线程照常给忙 rank 续料，
忙 rank 的门自然打开；空闲 rank 自己不消费也就不发布 cons，peer 喂它的
lane 至多停在门口（per-peer lane 互不干扰）。

**验证.** `--asym` 集成测试即为该场景的最小重现（rank1..3 主线程完全
阻塞，rank0 收满全部代数）；真实 server 场景由 smoke + 突发稳定性回归
覆盖。

---

## R1-4 — `SGLANG_DWDP_TRANSFER_MODE` 环境变量默认值（工程配套）

**动机.** 性能验证 agent 的 sweep 脚本以环境变量为配置面（如
`SGLANG_DWDP_PUSH_NOSPIN`），但 transfer mode 只有 `--dwdp-transfer-mode`
CLI 参数，脚本切 push 模式需要改命令行。

**修复 + 相关代码（`server_args.py`）.** `dwdp_transfer_mode` 的默认值改为
`os.environ.get("SGLANG_DWDP_TRANSFER_MODE", "pull")`：显式 CLI 参数优先级
不变，未给 CLI 参数时取环境变量，双方都未给时仍为 `pull`（默认行为不变）。
启动 push+nospin 的推荐环境组合：
`SGLANG_DWDP_TRANSFER_MODE=push SGLANG_DWDP_PUSH_NOSPIN=1`。
