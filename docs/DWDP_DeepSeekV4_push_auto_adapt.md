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

---

## R1-5 — 真实服务器死锁：sender 从线程改为独立进程（完全解耦的最终形态）

**现象.** R1-1..R1-4 集成测试全 PASS，但真实 tp4 服务器 2/2 必挂（一次
warmup、一次 ~8 个 decode token 后），4 rank 全部 watchdog 300s SIGQUIT。
heartbeat + `SIGUSR2` faulthandler 栈（`logs/server_push_r1_dump2.log`
L2391-2876）定位：主线程停在 mid-forward 的驱动调用里，sender 线程停在
CUDA 提交上，rank0 的 cons 镜像停在 0 而对端已喂到 next_gen=4——教科书式
跨进程死锁环。

**根因：context-quiesce 类驱动调用 + 同进程 sender 线程 = 跨 rank 死锁环.**
任何"持 context 锁等待 context/device 静默"的驱动操作，在 mid-forward 发生
时都会形成环：主线程持锁等静默 → 本 device 的 recv stream 停在等对端 push
→ 对端的 push 要靠对端 sender 线程提交 → 对端 sender 线程被对端自己的
静默操作挡住 → 环闭合，永不恢复。两个实锤触发点：
1. **DeepGEMM 编译钩子里的 `torch.cuda.empty_cache()`**（cudaFree 语义），
   含 `get_available_gpu_memory(empty_cache=True)` 的隐藏第二处调用。修复：
   `compile_utils.py` 在 `push_nospin_enabled()` 时跳过两处（惰性 import +
   ImportError 兜底）。修后对端从 0-3 代推进到 26-28 代——有效但不充分。
2. **triton 首次 launch 的 `cuModuleLoad`/`_init_handles`**（模块加载会同步
   context）。`CUDA_MODULE_LOADING=EAGER` 实测无效（`r1_eager.log` 冻结
   签名与之前完全一致），说明该路径不受此环境变量控制，逐点绕过不可行。

**修复：sender 搬进独立子进程（`push_sender_proc.py`）.** 这是"与本地
forward 完全解耦"的唯一彻底形态——线程共享 context 锁，永远可能被 forward
的任意驱动调用连坐；独立进程有自己的 CUDA context（`cuDevicePrimaryCtxRetain`），
setup 之后不再加载模块/不再 free，parked lane 无害：
- **子进程**（torch-free、sglang-free，`python push_sender_proc.py <ready_fd>`
  + stdin pickle spec）：fabric 句柄导入对端 buffer 页（push 模式本就强制
  fabric）与本 rank home shard 的 mnnvl 分配；cuIpc 打开对端计数控制块；
  mmap 对端 /dev/shm cons 镜像；按 (allocation, offset) 重建拷贝计划为绝对
  指针；逐 peer NON_BLOCKING stream，复刻 NospinLanes 的拉丁方 admit 门 +
  WAR 门 + `cuMemcpyDtoDAsync` + done 写；demand 循环 + 心跳
  （`[dwdp-sender-proc rN] hb ...`）+ 父进程死亡自检退出。
- **父进程**（`weight_manager_push.py`）：`_build_sender_proc_spec()` 用
  `cuMemExportToShareableHandle(h, FABRIC, 0)` 导出 src 句柄，
  `src_off = layout.data_offset + s*expert_bytes`，
  `dst_off = dst_tensor.data_ptr() - dst_slot_vas[(peer,slot)].va`，全部带
  越界断言；`_spawn_sender_proc()` ready-fd 握手（120s 超时 fail-fast）；
  `release()` terminate+wait。数据保留面：`transport.py` 保留
  `all_page_handles`/`dst_page_size`/`dst_slot_vas`，`ipc_events.py` 保留
  `_peer_ctrl_payloads`/`_peer_mirror_paths`。
- **回退**：`SGLANG_DWDP_SENDER_IN_THREAD=1` 保留线程版（集成测试直接构造
  `NospinLanes`/`NospinSenderThread`，协议参考实现不删）。
  `_compute_war_gaps` 唯一权威副本移居 `push_sender_proc.py`，父进程 import。

**验证.** `logs/server_push_r1_proc.log`：4 rank sender 进程全部握手成功；
warmup 期间 rank0 cons=0、对端跑到 387 代（此前必死点）——对端 sender 仅
降速到 next_gen=4 等待，无死锁，rank0 warmup 结束后追平到 387；
`The server is fired up and ready to roll!`；单条 greedy 请求正常（仅 DP0
忙时其 cons 独自跑到 ~874，空闲 rank 的 sender 进程持续按需喂它——方案的
"忙 rank 由闲 rank 喂"实景成立）。golden diff 门禁见 §验证/R1 汇总。

---

## R1 验证汇总（最终 HEAD `000b85a6d0`，基线 `cfa7d99996`）

按 skill「四、验证流程」逐项复跑（全部走 detach 脚本 + `*_DONE` 哨兵，
避免长耗时前台调用触发 idle 超时 / turn 退出孤儿化）：

1. **集成测试** `test_push_nospin_integration.py`：sym / asym / bw 全 PASS。
2. **Smoke**：`SGLANG_DWDP_PUSH_NOSPIN=0` 默认路径无回归；`=1` 连贯文本
   （completion_tokens=128）。
3. **正确性门禁（golden diff，新判据）**：golden 从**冻结仓
   `GOLDEN_ROOT`（HEAD `cfa7d99996`）pull 模式 DWDP 服务**采集（消除
   DWDP-vs-非DWDP 的系统性 FP8 舍入差），16 prompts × 256 tokens、SEED=42、
   贪心。被测 push+nospin 从 `ROOT` 起服，`DWDP_ATTACH=1` 复用同一服务器
   `MODE=check`。**结果 PASS=16 FAIL=0**：16 条 firstdiv 全 ≥34（无一命中
   `max-first-div=8` 的掉专家早分歧签名），rec15 与 golden 逐 token 完全一致。
   ratio 偏低（0.13–1.0）+ `dlogp≤0.40` 是贪心把良性 FP8 翻转沿后缀放大的
   预期现象，非正确性问题。产物：
   `sglang_base/logs/dwdp_check_20260816_095110/compare.txt`；golden：
   `sglang_base/logs/dwdp_golden_pull/capture_baseline.jsonl`。
4. **稳定性**：本轮两次完整 golden 采集（各 16×256）+ smoke + NVLink 负载
   期间服务器无 watchdog 超时、无 SIGQUIT，sender 子进程心跳持续
   （`submit_avg≈175–190 GB/s`）。（burst 多并发压测留待需要时补充。）
5. **简单 NVLink 带宽信号**（交性能 A/B 前）：32 并发持续 decode，warmup 后
   30s 稳态窗口 `nvidia-smi nvlink -gt d` 采样：**aggTX≈aggRX≈1436 GB/s**，
   四卡均衡（每卡 ≈359 GB/s）。
6. **性能 A/B**：不自跑，返回 Orchestrator。

运行方法（perf agent 用）：`run_gpt_dwdp.sh` 原命令 + 环境变量
`SGLANG_DWDP_TRANSFER_MODE=push SGLANG_DWDP_PUSH_NOSPIN=1`。

---

## R2-1 — 加深 push runway（默认 2→4，depth 3→5）填满拷贝流水，抬升 NVLink 占用

**现象 / 差距.** R1 正式带宽 gate（workdir `2f0038d7`，45×1s valid+stable）四卡
各 TX≈RX≈**385.4 GB/s**、聚合 1541.7 GB/s、链路占用 **40.3%**。fabric、端口方向池
（~770/dir）、all2all-push microbench（~577/dir）都远在其上——**不是被物理打满，是
被喂不满**。gate 判据要求每卡 TX、RX 均 **≥600 GB/s**（双向、逐卡，非聚合），R1 差
一大截。

**根因.** R1 sender 心跳（`logs/server_push_r1_proc.log` 尾部）显示稳态
`next_gen == cons + war_gap`：以 runway=2、depth=3，sender 只把约 2 代拷贝预下发到
device lane 上，其余全靠 host demand loop 现算现发。每层的 WAR/admit 门都读接收方在
device 上写的 `cons` 单调字（compute stream 写，无 host 往返），本可让 copy engine
以计算速度连续释放；但 host 侧的重填要经过「poll cons 镜像（DtoH async）→ 判 WAR →
`cuMemcpyDtoDAsync` 下发」这条链，一旦它赶不上 copy engine 抽干那 2 代排队工作，lane
stream 就在层中途见底、线路空转。全 mesh 下四卡互为 3 收 3 发，任一卡的空档都会让对端
admit 门等待，空转互相放大 → 稳态只有 40% 占用。`submit_avg≈155–162 GB/s`/rank（提交
速率，非线路速率）也印证 host 提交侧是节流点。

**修复 + 相关代码.** 把 `push_runway()` 默认 2→4（`ipc_events.py`），
`SGLANG_DWDP_PUSH_NOSPIN=1` 时 depth = runway+1 = 5（`dwdp_manager.py:108`
`num_slots=(push_runway()+1)`，日志 `runway=4 -> 5 receive buffer slots`）。更深的
runway 让更多**device 门控**的拷贝始终排在 lane 上，copy engine 按门（读 device 上的
`cons` 字）自行以计算速度释放，不再等 host 重填循环——**隐藏延迟、不增字节，逐字节
搬运内容与协议不变**。depth 5 比 depth 3 多 2 个接收槽（本 43 层模型每槽约 4.5 GB，
+~9 GB/卡），仍在 R1 实测 ~32.4 GB/卡（`available_gpu_mem=32.38 GB`）的 KV 后余量内。
改动只落在 `SGLANG_DWDP_PUSH_NOSPIN=1` 门控内（default/pull/ring/semaphore 路径按
`push_nospin` 分支恒取 2 槽，逐字节不变）；两条不变量保持：接收方仍无独立线程
（recv-stream 队列级 `cuStreamWaitValue` + 轻量 event），sender 仍是独立进程（demand
clock 驱动，只是流水更深）。WAR gap 数随 depth 由 `_compute_war_gaps(num_steps, depth)`
自动重算，无需改协议。

**定位手段.** ① R1 心跳日志尾部 `next_gen`−`cons` 恒为 war_gap，且 `submit_avg` 稳在
~158 GB/s « 线路 385 GB/s，说明瓶颈在「预下发深度 / host 重填」而非 copy engine 本身；
② 对照 `DWDP_NVLink带宽天花板实验.md` 的天花板表（40.3% « all2all-push 60% « 端口池
80%）确认线路有余量；③ depth 由 runway 唯一决定（`dwdp_manager.py`
`num_slots=push_runway()+1`），故只调一个默认值即可加深流水，可用
`SGLANG_DWDP_PUSH_RUNWAY` 再扫。

> 本轮属探索性带宽调优（非 bug 修复）：把「加深流水」作为 R2 第一杠杆先验证方向，
> 待 Orchestrator 性能 A/B 回报后按 skill「三、5」定基线（好→在其上继续；不好→
> 备份分支留档后回退再试其它杠杆，如放宽 sender 节流 `_ENQUEUE_LIMIT`/`_IDLE_SLEEP_S`
> 或多拷贝流）。
