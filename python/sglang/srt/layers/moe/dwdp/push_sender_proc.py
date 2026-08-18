"""Standalone DWDP no-spin push SENDER PROCESS (the scheme's point 2).

Why a process and not a thread: the sender must be *fully decoupled from the
local forward* (方案要求"与本地forward完全解耦"). An in-process thread can
never guarantee that — it shares the CUDA context (and the driver's context
lock) with the scheduler's main thread. Any context-quiescing driver call the
forward performs (torch.cuda.empty_cache -> cudaFree, triton first-launch
cuModuleLoad, ...) holds that lock while waiting for the device to go idle;
the device is parked on cross-rank pushes; the pushes need this rank's sender
thread; the thread blocks on the very lock being held -> permanent cross-rank
deadlock (observed live: 4 ranks' faulthandler dumps in
docs/DWDP_DeepSeekV4_push_auto_adapt.md, R1 hang analysis).

In its own process the sender owns a private CUDA context on the same device:
 * scheduler-side quiesce ops cannot block it (different context/lock);
 * its own context never loads modules or frees memory after setup, so its
   pacing-parked lane streams are never waited on by anything;
 * all memory it touches is already cross-process shareable by construction:
   peer buffers + my home shard are FABRIC VMM allocations (push mode requires
   fabric), the counter blocks are cuIpc allocations, the cons demand clocks
   are /dev/shm mirrors.

This file is intentionally torch-free and sglang-import-free: the parent
launches it as `python push_sender_proc.py <ready_fd>` (by absolute path, no
package import) and pickles a spec dict over stdin. Protocol logic (WAR gaps,
Latin-square admit order, demand pacing) mirrors weight_manager_push.NospinLanes
/ NospinSenderThread, which remain the in-process reference (integration test
+ SGLANG_DWDP_SENDER_IN_THREAD=1 fallback).
"""

from __future__ import annotations

import mmap
import os
import pickle
import struct
import sys
import time

_COUNTER_STRIDE_WORDS = 16  # keep in sync with ipc_events.PushCounterSet
_IDLE_SLEEP_S = 50e-6
_ENQUEUE_LIMIT = 16


def _check(r, label: str):
    from cuda.bindings import driver as cuda

    err = r[0] if isinstance(r, tuple) else r
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label}: {err}")
    return r[1] if isinstance(r, tuple) and len(r) > 1 else None


def _compute_war_gaps(num_steps: int, depth: int):
    """WAR distance (in generations) before each MoE step's slot is reused.

    Canonical copy (weight_manager_push imports it from here). With layers
    statically bound to slot moe_order % depth, step i's slot was last used
    depth generations ago WITHIN a pass (i >= depth), but for the first
    `depth` steps of a pass the previous occupant is the LAST user of that
    slot in the previous pass — j = i + depth*((num_steps-1-i)//depth) steps
    into that pass — giving gap = i + num_steps - j. Sending generation g
    therefore requires cons >= g - gap[(g-1) % num_steps].
    """
    gaps = []
    for i in range(num_steps):
        if i >= depth:
            gaps.append(depth)
        else:
            j = i + depth * ((num_steps - 1 - i) // depth)
            gaps.append(i + num_steps - j)
    return gaps


def _cons_offset() -> int:
    return 0


def _done_offset(sender_rank: int) -> int:
    return (1 + sender_rank) * _COUNTER_STRIDE_WORDS * 4


def _log(rank: int, msg: str) -> None:
    print(f"[dwdp-sender-proc r{rank}] {msg}", flush=True)


def sender_main(spec: dict, ready_fd: int = -1) -> None:
    from cuda.bindings import driver as cuda

    rank = spec["dwdp_rank"]
    size = spec["dwdp_size"]
    dev = spec["device_id"]
    num_steps = spec["num_steps"]
    gaps = _compute_war_gaps(num_steps, spec["depth"])
    # R3: admit ordering between senders. Default OFF -> all senders write a
    # receiver concurrently (in-degree N-1, the natural all2all-push pattern).
    # Correctness holds without it: disjoint per-sender expert ranges, the
    # receiver's RAW gate still waits every sender's done>=gen, the per-sender
    # WAR gate still blocks slot reuse. See ipc_events.push_admit_enabled().
    admit = spec.get("admit", False)
    page_size = spec["page_size"]
    gran = spec["granularity"]
    parent_pid = spec["parent_pid"]

    _check(cuda.cuInit(0), "cuInit")
    ctx = _check(cuda.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain")
    _check(cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    FABRIC = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC

    def _rw_desc():
        d = cuda.CUmemAccessDesc()
        d.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        d.location.id = dev
        d.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        return d

    def _import_fabric(fb: bytes) -> int:
        return int(
            _check(
                cuda.cuMemImportFromShareableHandle(fb, FABRIC),
                "cuMemImportFromShareableHandle",
            )
        )

    def _map_pages(pages) -> int:
        """Map a slot's fabric pages contiguously at a fresh VA (mirror of
        transport._import_peer_pages)."""
        total = len(pages) * page_size
        va = int(
            _check(cuda.cuMemAddressReserve(total, gran, 0, 0), "cuMemAddressReserve")
        )
        for i, fb in enumerate(pages):
            if fb is None:
                continue
            h = _import_fabric(fb)
            _check(
                cuda.cuMemMap(va + i * page_size, page_size, 0, h, 0), "cuMemMap page"
            )
        _check(cuda.cuMemSetAccess(va, total, [_rw_desc()], 1), "cuMemSetAccess")
        return va

    def _map_single(fb: bytes, nbytes: int) -> int:
        va = int(
            _check(cuda.cuMemAddressReserve(nbytes, gran, 0, 0), "cuMemAddressReserve")
        )
        _check(cuda.cuMemMap(va, nbytes, 0, _import_fabric(fb), 0), "cuMemMap src")
        _check(cuda.cuMemSetAccess(va, nbytes, [_rw_desc()], 1), "cuMemSetAccess src")
        return va

    # Peer buffer slots (copy destinations).
    slot_va = {}
    for (peer, slot), pages in spec["peer_slot_pages"].items():
        slot_va[(peer, slot)] = _map_pages(pages)

    # My home-shard allocations (copy sources; content is the constant shard
    # seeded at link setup — this process never reads local forward state).
    src_va = {}
    for key, (fb, nbytes) in spec["src_handles"].items():
        src_va[key] = _map_single(fb, nbytes)

    # Peer counter control blocks (cuIpc; done words + device cons).
    peer_ctrl = {}
    ipc_cache = {}
    for peer, (hb, off) in spec["peer_ctrl"].items():
        base = ipc_cache.get(hb)
        if base is None:
            h = cuda.CUipcMemHandle()
            h.reserved = hb
            base = int(
                _check(
                    cuda.cuIpcOpenMemHandle(
                        h, int(cuda.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
                    ),
                    "cuIpcOpenMemHandle ctrl",
                )
            )
            ipc_cache[hb] = base
        peer_ctrl[peer] = base + off

    # Cons demand clocks: plain CPU loads of the /dev/shm mirrors.
    def _attach_mirror(path: str):
        fd = os.open(path, os.O_RDONLY)
        m = mmap.mmap(fd, 4096, prot=mmap.PROT_READ)
        os.close(fd)
        return m

    mirrors = {peer: _attach_mirror(p) for peer, p in spec["peer_mirrors"].items()}
    my_mirror = (
        _attach_mirror(spec["my_mirror"]) if spec.get("my_mirror") else None
    )

    # Resolve the copy plan to absolute child-context pointers:
    # plan[peer][step] = [(src_ptr, dst_ptr, nbytes), ...]
    plan = {}
    plan_bytes = {}
    for peer, steps in spec["plan"].items():
        resolved = []
        per_step_bytes = []
        for entries in steps:
            out = []
            total = 0
            for src_key, src_off, slot, dst_off, nbytes in entries:
                out.append(
                    (
                        src_va[src_key] + src_off,
                        slot_va[(peer, slot)] + dst_off,
                        nbytes,
                    )
                )
                total += nbytes
            resolved.append(out)
            per_step_bytes.append(total)
        plan[peer] = resolved
        plan_bytes[peer] = per_step_bytes

    # One lane stream per peer receiver.
    peers = [(rank + k) % size for k in range(1, size)]
    nonblock = int(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
    streams = {p: _check(cuda.cuStreamCreate(nonblock), "cuStreamCreate") for p in peers}

    WAIT_GEQ = int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)
    WRITE_DEFAULT = int(cuda.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT)

    def _war_threshold(gen: int) -> int:
        return max(0, gen - gaps[(gen - 1) % num_steps])

    def _enqueue_gen(peer: int, gen: int) -> int:
        stream = streams[peer]
        # Admit gate (device): rotated Latin-square order at this receiver.
        # R3: OFF by default so all senders write the receiver concurrently
        # (in-degree N-1); RAW gate + per-sender WAR gate keep it correct.
        if admit:
            my_phase = (peer - rank) % size
            for q in range(size):
                if q == peer or q == rank:
                    continue
                need = gen if (peer - q) % size < my_phase else gen - 1
                if need > 0:
                    _check(
                        cuda.cuStreamWaitValue32(
                            stream, peer_ctrl[peer] + _done_offset(q), need, WAIT_GEQ
                        ),
                        "admit wait",
                    )
        # WAR gate (device backstop; host pacing pre-satisfies it).
        thr = _war_threshold(gen)
        if thr > 0:
            _check(
                cuda.cuStreamWaitValue32(
                    stream, peer_ctrl[peer] + _cons_offset(), thr, WAIT_GEQ
                ),
                "war guard",
            )
        step = (gen - 1) % num_steps
        for src_ptr, dst_ptr, nbytes in plan[peer][step]:
            _check(
                cuda.cuMemcpyDtoDAsync(dst_ptr, src_ptr, nbytes, stream),
                "payload copy",
            )
        _check(
            cuda.cuStreamWriteValue32(
                stream, peer_ctrl[peer] + _done_offset(rank), gen, WRITE_DEFAULT
            ),
            "signal done",
        )
        return plan_bytes[peer][step]

    if ready_fd >= 0:
        os.write(ready_fd, b"R")
        os.close(ready_fd)
    _log(rank, f"ready: {len(slot_va)} peer slots, {len(src_va)} src handles, "
               f"peers={peers}, depth={spec['depth']}, num_steps={num_steps}")

    # Demand loop (mirror of NospinSenderThread._run).
    def _cons(peer: int) -> int:
        return struct.unpack_from("<i", mirrors[peer], 0)[0]

    hb_every = spec.get("hb_s", 10.0)
    hb_next = time.time() + hb_every if hb_every > 0 else float("inf")
    next_gen = {p: 1 for p in peers}
    total_bytes = 0
    t0 = time.time()
    n_iter = 0
    ppid_next = time.time() + 1.0
    while True:
        n_iter += 1
        progressed = 0
        for peer in peers:
            cons = _cons(peer)
            gen = next_gen[peer]
            n = 0
            while n < _ENQUEUE_LIMIT and cons >= _war_threshold(gen):
                total_bytes += _enqueue_gen(peer, gen)
                gen += 1
                n += 1
            next_gen[peer] = gen
            progressed += n
        now = time.time()
        if now >= hb_next:
            hb_next = now + hb_every
            state = {p: (next_gen[p], _cons(p)) for p in peers}
            my_cons = (
                struct.unpack_from("<i", my_mirror, 0)[0] if my_mirror else -1
            )
            rate = total_bytes / 1e9 / max(now - t0, 1e-9)
            _log(
                rank,
                f"hb iter={n_iter} my_cons(dev)={my_cons} "
                f"peer:(next_gen,cons)={state} total={total_bytes/1e9:.1f}GB "
                f"submit_avg={rate:.1f}GB/s",
            )
        if now >= ppid_next:
            ppid_next = now + 1.0
            if os.getppid() != parent_pid:
                _log(rank, "parent gone; exiting")
                return
        if progressed == 0:
            time.sleep(_IDLE_SLEEP_S)


def main() -> None:
    ready_fd = int(sys.argv[1]) if len(sys.argv) > 1 else -1
    spec = pickle.load(sys.stdin.buffer)
    try:
        sender_main(spec, ready_fd)
    except Exception:
        import traceback

        _log(spec.get("dwdp_rank", -1), "FATAL:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
