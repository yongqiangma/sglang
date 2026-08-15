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
