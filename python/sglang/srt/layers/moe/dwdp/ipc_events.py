# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""Interprocess CUDA event management for push/ring DWDP transfer modes.

Push/ring modes require cross-rank synchronization:
  * WAR: writer must wait receiver's compute to consume before overwriting
  * RAW (push): receiver waits all senders' push events before compute
  * RAW (ring): forwarder waits predecessor's push event before forwarding

All events use CU_EVENT_INTERPROCESS | CU_EVENT_DISABLE_TIMING and are
exchanged via dist.all_gather_object on the CPU process group.
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda

logger = logging.getLogger(__name__)

# Stream memory-op flags for the no-spin counter path (queue-level, zero SM burn).
_WRITE_VALUE = int(cuda.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT)
_WAIT_GEQ = int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)


def push_semaphore_enabled() -> bool:
    """GPU-side per-receiver semaphore for push mode (SGLANG_DWDP_PUSH_SEMAPHORE=1).

    When on, each receiver owns one atomicCAS_system lock per double-buffer slot; a
    sender must acquire the target's lock before writing and release it after, so at
    most one writer touches a receiver at a time (incast off). Measured +12% push
    NVLink BW at 0-compute on 4xGB200 vs the fixed single-stream order. Off = the
    original single copy_stream, fixed peer order, no lock (bitwise-unchanged path).
    """
    return os.environ.get("SGLANG_DWDP_PUSH_SEMAPHORE", "0").lower() in (
        "1",
        "true",
        "yes",
    )


def push_nospin_debug_enabled() -> bool:
    """Per-bump/publish counter tracing for PushCounterSet (SGLANG_DWDP_PUSH_NOSPIN_DEBUG=1).

    Debug-only, off by default: logs every counter_signal_done/counter_publish_consume
    call so a stalled run's logs can be diffed for a missed bump (push/consume desync).
    See PushCounterSet docstring."""
    return os.environ.get("SGLANG_DWDP_PUSH_NOSPIN_DEBUG", "0").lower() in (
        "1",
        "true",
        "yes",
    )


def push_nospin_enabled() -> bool:
    """Strict no-spin push arbitration (SGLANG_DWDP_PUSH_NOSPIN=1).

    Receiver-clocked, zero-arbitration scheduling. No lock, no device spin, no host
    round-trip. A fixed rotated (Latin-square) phase order makes each global round a
    conflict-free permutation: out-degree<=1 via a single egress stream, in-degree<=1
    via the receiver's MONOTONIC "done" landed-counter. A sender for phase k parks at
    queue level on cuStreamWaitValue(done[R] >= threshold) before its DMA — the
    receiver's bumped counter IS the "invitation" admitting the next writer. Losers
    never spin; they wait at queue level (zero SM, zero host).

    Measured on idle 4xGB200 (256MiB shard): 2.77x push NVLink BW WITH 5ms compute
    (vs device-spin two-lock 2.52x and the recv-lock semaphore 2.26x) and 3.29x at
    0-compute. Takes precedence over SGLANG_DWDP_PUSH_SEMAPHORE when both are set.
    Off = the original single copy_stream, fixed peer order, no counters (bitwise-
    unchanged path). See logs/nsys_capture/p2p_push_receiver_driven.py (sched=varC).
    """
    return os.environ.get("SGLANG_DWDP_PUSH_NOSPIN", "0").lower() in (
        "1",
        "true",
        "yes",
    )


def _check(r, label: str):
    err = r[0] if isinstance(r, tuple) else r
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label}: {err}")
    return r[1] if isinstance(r, tuple) and len(r) > 1 else None


def _new_ipc_event() -> int:
    """Create a new interprocess CUDA event (no timing)."""
    flags = int(cuda.CUevent_flags.CU_EVENT_INTERPROCESS) | int(
        cuda.CUevent_flags.CU_EVENT_DISABLE_TIMING
    )
    return _check(cuda.cuEventCreate(flags), "cuEventCreate(IPC)")


def _export_event(ev: int) -> bytes:
    """Export an IPC event to shareable bytes."""
    handle = _check(cuda.cuIpcGetEventHandle(ev), "cuIpcGetEventHandle")
    return bytes(handle.reserved)


def _import_event(handle_bytes: bytes) -> int:
    """Import an IPC event from peer-exchanged bytes."""
    h = cuda.CUipcEventHandle()
    h.reserved = handle_bytes
    return _check(cuda.cuIpcOpenEventHandle(h), "cuIpcOpenEventHandle")


# --- GPU-side per-receiver semaphore (push mode, opt-in) ---------------------

# Two 1-thread kernels gating the copy: acquire spins on a system-scope CAS so the
# lock is visible across GPUs over NVLink/fabric; release fences then clears it.
_LOCK_KERNEL_SRC = b"""
extern "C" __global__ void dwdp_acquire_lock(int *lock) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (atomicCAS_system(lock, 0, 1) != 0) {
            __nanosleep(64);
        }
    }
}
extern "C" __global__ void dwdp_release_lock(int *lock) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        atomicExch_system(lock, 0);
    }
}
"""


def _mem_handle_bytes(ptr: int) -> bytes:
    return bytes(_check(cuda.cuIpcGetMemHandle(int(ptr)), "cuIpcGetMemHandle").reserved)


def _open_mem_handle(handle_bytes: bytes) -> int:
    h = cuda.CUipcMemHandle()
    h.reserved = handle_bytes
    return int(
        _check(
            cuda.cuIpcOpenMemHandle(
                h, int(cuda.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
            ),
            "cuIpcOpenMemHandle",
        )
    )


class PushSemaphoreSet:
    """Per-receiver GPU spin-lock for push mode: one int32 lock per (owner, buf).

    Each rank owns a lock vector (one slot per double buffer). A sender acquires the
    *target* rank's lock for that buf before its remote write and releases it after,
    so a receiver has at most one concurrent writer. Locks live in device memory,
    shared cross-process via IPC mem handles; the acquire/release kernels are
    nvrtc-compiled at init (no nvcc needed). See push_semaphore_enabled().
    """

    def __init__(
        self,
        dwdp_rank: int,
        dwdp_size: int,
        num_buffers: int,
        device_id: int,
        group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._num_buffers = num_buffers
        self._device_id = device_id
        self._acq_fn, self._rel_fn = self._compile_kernels(device_id)

        # My lock vector: one int32 per buffer, zero = free. Keep the tensor alive.
        self._lock = torch.zeros(num_buffers, dtype=torch.int32, device=f"cuda:{device_id}")
        self._lock_ptr = int(self._lock.data_ptr())
        # Peer lock base pointers (opened after exchange): peer -> device ptr.
        self._peer_lock_base: Dict[int, int] = {}
        self._opened_handles: List[int] = []

        if group is not None:
            self._exchange(group)

    @staticmethod
    def _compile_kernels(device_id: int):
        from cuda.bindings import nvrtc

        def nvck(r, lbl):
            err = r[0] if isinstance(r, tuple) else r
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"{lbl}: {err}")
            return r[1] if isinstance(r, tuple) and len(r) > 1 else None

        prog = nvck(
            nvrtc.nvrtcCreateProgram(_LOCK_KERNEL_SRC, b"dwdp_lock.cu", 0, [], []),
            "nvrtcCreateProgram",
        )
        major = _check(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device_id,
            ),
            "ccmajor",
        )
        minor = _check(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device_id,
            ),
            "ccminor",
        )
        opt = bytes(f"--gpu-architecture=sm_{major}{minor}", "ascii")
        res = nvrtc.nvrtcCompileProgram(prog, 1, [opt])
        if (res[0] if isinstance(res, tuple) else res) != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            logsz = nvck(nvrtc.nvrtcGetProgramLogSize(prog), "logsize")
            buf = b" " * logsz
            nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(
                f"nvrtc compile of DWDP lock kernels failed:\n"
                f"{buf.decode(errors='replace')}"
            )
        ptxsz = nvck(nvrtc.nvrtcGetPTXSize(prog), "ptxsize")
        ptx = b" " * ptxsz
        nvck(nvrtc.nvrtcGetPTX(prog, ptx), "getptx")
        mod = _check(cuda.cuModuleLoadData(ptx), "moduleLoad")
        acq = _check(cuda.cuModuleGetFunction(mod, b"dwdp_acquire_lock"), "getfn acquire")
        rel = _check(cuda.cuModuleGetFunction(mod, b"dwdp_release_lock"), "getfn release")
        return acq, rel

    def _exchange(self, group: dist.ProcessGroup) -> None:
        cpu_group = group.cpu_group
        my_handle = _mem_handle_bytes(self._lock_ptr)
        all_handles = [None] * self._dwdp_size
        dist.all_gather_object(all_handles, my_handle, group=cpu_group)
        for peer in range(self._dwdp_size):
            if peer == self._dwdp_rank:
                continue
            base = _open_mem_handle(all_handles[peer])
            self._peer_lock_base[peer] = base
            self._opened_handles.append(base)

    def _launch(self, fn, lock_ptr: int, stream: torch.cuda.Stream) -> None:
        p = ctypes.c_void_p(int(lock_ptr))
        arg = (ctypes.c_void_p * 1)(
            ctypes.cast(ctypes.pointer(p), ctypes.c_void_p).value
        )
        _check(
            cuda.cuLaunchKernel(
                fn, 1, 1, 1, 1, 1, 1, 0, int(stream.cuda_stream),
                ctypes.addressof(arg), 0,
            ),
            "launch dwdp lock kernel",
        )

    def acquire_peer(self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream) -> None:
        base = self._peer_lock_base[peer_rank]
        self._launch(self._acq_fn, base + buf_idx * 4, stream)

    def release_peer(self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream) -> None:
        base = self._peer_lock_base[peer_rank]
        self._launch(self._rel_fn, base + buf_idx * 4, stream)

    def release(self) -> None:
        for base in self._opened_handles:
            cuda.cuIpcCloseMemHandle(base)
        self._opened_handles.clear()
        self._peer_lock_base.clear()


# --- GPU-side monotonic counters (strict no-spin push, opt-in) ----------------

# One 1-thread kernel: fence THEN bump the receiver's landed-counter by 1. The bump
# targets the RECEIVER's memory across NVLink, so it must be system-scope or the
# receiver's cuStreamWaitValue may never observe it. The fence orders the payload
# copy before the counter increment (RAW visibility).
_BUMP_KERNEL_SRC = b"""
extern "C" __global__ void dwdp_bump_done(int *done) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        atomicAdd_system(done, 1);
    }
}
"""


def _mem_handle_with_offset(ptr: int) -> Tuple[bytes, int]:
    """A CUDA IPC mem handle refers to the whole physical ALLOCATION;
    cuIpcOpenMemHandle returns that allocation's base, NOT ptr. torch's caching
    allocator packs several small tensors (done/cons) into ONE block at different
    offsets, so we MUST record ptr's offset within its allocation and re-add it after
    opening — else a sender's bump lands on the wrong control word."""
    r = cuda.cuMemGetAddressRange(int(ptr))
    if (r[0] if isinstance(r, tuple) else r) != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemGetAddressRange: {r[0]}")
    base_ptr = int(r[1])
    hb = _mem_handle_bytes(ptr)
    return hb, int(ptr) - base_ptr


def _open_mem_with_offset(shared: Tuple[bytes, int], cache: Dict[bytes, int]) -> int:
    """Open an IPC allocation and re-add the tensor's intra-allocation offset. Opening
    the same handle twice in one context errors (ALREADY_MAPPED), so cache the opened
    base per handle (done/cons share one block -> one handle)."""
    hb, off = shared
    base = cache.get(hb)
    if base is None:
        base = _open_mem_handle(hb)
        cache[hb] = base
    return base + off


class PushCounterSet:
    """Strict no-spin push arbitration via monotonic stream memory-op counters.

    Each rank owns two int32 vectors, one entry per double-buffer slot:
      * done[slot] (RAW, sender->receiver): each winning sender atomicAdd_system(1)
        after its copy lands; the receiver waits done[slot] >= gen*(N-1). Also used as
        the receiver "invitation" clock that admits the next phase's writer.
      * cons[slot] (WAR, receiver->sender): the receiver publishes cons[slot]=gen once
        its compute consumed generation gen; a sender waits peer_cons[slot] >= gen-1
        before overwriting.
    Both counters are MONOTONIC for the process lifetime (never reset) so there is no
    cross-process reset-ordering race; the GEQ compare is cyclic (wraparound-safe).
    Counters live in device memory, shared cross-process via IPC mem handles. The
    bump kernel is nvrtc-compiled to CUBIN at init. See push_nospin_enabled().
    """

    def __init__(
        self,
        dwdp_rank: int,
        dwdp_size: int,
        num_buffers: int,
        device_id: int,
        group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._num_buffers = num_buffers
        self._device_id = device_id
        self._debug = push_nospin_debug_enabled()
        self._bump_fn = self._compile_bump(device_id)

        dev = f"cuda:{device_id}"
        # My counters (receiver role). Keep tensors alive for the process lifetime.
        self._done = torch.zeros(num_buffers, dtype=torch.int32, device=dev)
        self._cons = torch.zeros(num_buffers, dtype=torch.int32, device=dev)
        self._done_ptr = int(self._done.data_ptr())
        self._cons_ptr = int(self._cons.data_ptr())

        # Peer counter base pointers (opened after exchange): peer -> device ptr.
        self._peer_done: Dict[int, int] = {}
        self._peer_cons: Dict[int, int] = {}
        self._open_cache: Dict[bytes, int] = {}

        # Generation bookkeeping (host-side, per (peer, slot) sender / per-slot recv).
        self._push_gen: Dict[Tuple[int, int], int] = {
            (p, s): 0
            for p in range(dwdp_size)
            if p != dwdp_rank
            for s in range(num_buffers)
        }
        self._consume_gen: List[int] = [0] * num_buffers

        if group is not None:
            self._exchange(group)

    @staticmethod
    def _compile_bump(device_id: int):
        from cuda.bindings import nvrtc

        def nvck(r, lbl):
            err = r[0] if isinstance(r, tuple) else r
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"{lbl}: {err}")
            return r[1] if isinstance(r, tuple) and len(r) > 1 else None

        prog = nvck(
            nvrtc.nvrtcCreateProgram(_BUMP_KERNEL_SRC, b"dwdp_bump.cu", 0, [], []),
            "nvrtcCreateProgram(bump)",
        )
        major = _check(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device_id,
            ),
            "ccmajor",
        )
        minor = _check(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device_id,
            ),
            "ccminor",
        )
        opt = bytes(f"--gpu-architecture=sm_{major}{minor}", "ascii")
        res = nvrtc.nvrtcCompileProgram(prog, 1, [opt])
        if (res[0] if isinstance(res, tuple) else res) != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            logsz = nvck(nvrtc.nvrtcGetProgramLogSize(prog), "logsize")
            buf = b" " * logsz
            nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(
                "nvrtc compile of DWDP bump kernel failed:\n"
                f"{buf.decode(errors='replace')}"
            )
        # Emit CUBIN (SASS), not PTX: on boxes where nvrtc is newer than the driver,
        # the driver's PTX JIT rejects nvrtc's PTX version
        # (CUDA_ERROR_UNSUPPORTED_PTX_VERSION). A CUBIN for this exact sm_XX loads
        # directly, bypassing the JIT. We compile per-rank for the local GPU.
        cubinsz = nvck(nvrtc.nvrtcGetCUBINSize(prog), "cubinsize")
        cubin = b" " * cubinsz
        nvck(nvrtc.nvrtcGetCUBIN(prog, cubin), "getcubin")
        mod = _check(cuda.cuModuleLoadData(cubin), "moduleLoad(bump)")
        return _check(cuda.cuModuleGetFunction(mod, b"dwdp_bump_done"), "getfn bump")

    def _exchange(self, group: dist.ProcessGroup) -> None:
        cpu_group = group.cpu_group
        my_payload = {
            "done": _mem_handle_with_offset(self._done_ptr),
            "cons": _mem_handle_with_offset(self._cons_ptr),
        }
        all_payloads = [None] * self._dwdp_size
        dist.all_gather_object(all_payloads, my_payload, group=cpu_group)
        for peer in range(self._dwdp_size):
            if peer == self._dwdp_rank:
                continue
            self._peer_done[peer] = _open_mem_with_offset(
                all_payloads[peer]["done"], self._open_cache
            )
            self._peer_cons[peer] = _open_mem_with_offset(
                all_payloads[peer]["cons"], self._open_cache
            )

    def _bump(self, done_ptr: int, stream: torch.cuda.Stream) -> None:
        p = ctypes.c_void_p(int(done_ptr))
        arg = (ctypes.c_void_p * 1)(
            ctypes.cast(ctypes.pointer(p), ctypes.c_void_p).value
        )
        _check(
            cuda.cuLaunchKernel(
                self._bump_fn, 1, 1, 1, 1, 1, 1, 0, int(stream.cuda_stream),
                ctypes.addressof(arg), 0,
            ),
            "launch dwdp bump kernel",
        )

    # --- sender role (writing INTO peer's slot) ---

    def war_wait(self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream) -> int:
        """WAR: block `stream` until peer consumed my previous generation of this slot.
        Advances my push generation and returns it (the generation this push writes)."""
        self._push_gen[(peer_rank, buf_idx)] += 1
        gen = self._push_gen[(peer_rank, buf_idx)]
        if self._debug:
            logger.info(
                f"[nospin-debug] war_wait rank={self._dwdp_rank} peer={peer_rank} "
                f"buf={buf_idx} wait_cons>={gen - 1} (this push's gen={gen})"
            )
        _check(
            cuda.cuStreamWaitValue32(
                int(stream.cuda_stream),
                self._peer_cons[peer_rank] + buf_idx * 4,
                gen - 1,
                _WAIT_GEQ,
            ),
            f"war_wait r{peer_rank} b{buf_idx}",
        )
        return gen

    def admit_wait(
        self, peer_rank: int, buf_idx: int, phase: int, gen: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Invitation gate: block `stream` until peer's done counter shows the
        phase-(phase-1) writer of this generation landed. done>= (gen-1)*(N-1)+(phase-1).
        phase is 1-based over the (N-1) targets. For phase 1 the threshold is just the
        prior generation's completion (fully consistent with the WAR release)."""
        threshold = (gen - 1) * (self._dwdp_size - 1) + (phase - 1)
        _check(
            cuda.cuStreamWaitValue32(
                int(stream.cuda_stream),
                self._peer_done[peer_rank] + buf_idx * 4,
                threshold,
                _WAIT_GEQ,
            ),
            f"admit_wait r{peer_rank} b{buf_idx} phase{phase}",
        )

    def signal_done(self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream) -> None:
        """RAW: after my copy into peer's slot is enqueued, bump peer's done counter."""
        if self._debug:
            gen = self._push_gen[(peer_rank, buf_idx)]
            logger.info(
                f"[nospin-debug] signal_done rank={self._dwdp_rank} -> peer={peer_rank} "
                f"buf={buf_idx} gen={gen}"
            )
        self._bump(self._peer_done[peer_rank] + buf_idx * 4, stream)

    # --- receiver role (my own slot) ---

    def wait_all_landed(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        """RAW gate: wait until all (N-1) senders' writes for the current generation of
        my slot have landed. done[slot] >= gen*(N-1) (monotonic)."""
        self._consume_gen[buf_idx] += 1
        gen = self._consume_gen[buf_idx]
        if self._debug:
            logger.info(
                f"[nospin-debug] wait_all_landed rank={self._dwdp_rank} buf={buf_idx} "
                f"wait_done>={gen * (self._dwdp_size - 1)} (my consume gen={gen})"
            )
        _check(
            cuda.cuStreamWaitValue32(
                int(stream.cuda_stream),
                self._done_ptr + buf_idx * 4,
                gen * (self._dwdp_size - 1),
                _WAIT_GEQ,
            ),
            f"wait_all_landed b{buf_idx}",
        )

    def publish_consume(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        """WAR release: publish that my compute consumed this generation of my slot, so
        senders may fill the next generation. cons[slot] = gen (matches wait_all_landed)."""
        gen = self._consume_gen[buf_idx]
        if self._debug:
            logger.info(
                f"[nospin-debug] publish_consume rank={self._dwdp_rank} buf={buf_idx} gen={gen}"
            )
        _check(
            cuda.cuStreamWriteValue32(
                int(stream.cuda_stream),
                self._cons_ptr + buf_idx * 4,
                gen,
                _WRITE_VALUE,
            ),
            f"publish_consume b{buf_idx}",
        )

    def prime_consume(self, stream: torch.cuda.Stream) -> None:
        """Pre-publish consume=0 for every slot so the very first push's WAR wait
        (peer_cons >= 0) is satisfied immediately (they start at 0 already; this is a
        no-op ordering anchor kept for symmetry with the event path)."""
        for b in range(self._num_buffers):
            _check(
                cuda.cuStreamWriteValue32(
                    int(stream.cuda_stream), self._cons_ptr + b * 4, 0, _WRITE_VALUE
                ),
                f"prime_consume b{b}",
            )

    def release(self) -> None:
        for base in set(self._open_cache.values()):
            cuda.cuIpcCloseMemHandle(base)
        self._open_cache.clear()
        self._peer_done.clear()
        self._peer_cons.clear()



class IpcEventSet:
    """Manages interprocess CUDA events for cross-rank push/ring synchronization.

    For **push** mode (all2all):
      - consume_ev[buf]: I record after my compute reads buf. Senders WAR-wait this.
      - push_ev[sender_rank][buf]: sender records after writing my buf. I RAW-wait all.

    For **ring** mode:
      - consume_ev[buf]: I record after compute. Predecessor WAR-waits.
      - ring_push_ev[buf][step]: I record after writing successor's buf at step k.
        Successor waits ring_push_ev[buf][k-1] (forward-RAW) and
        ring_push_ev[buf][nsteps-1] (compute-RAW).
    """

    def __init__(
        self,
        dwdp_rank: int,
        dwdp_size: int,
        mode: str,
        num_buffers: int = 2,
        group: Optional[dist.ProcessGroup] = None,
    ):
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._mode = mode
        self._num_buffers = num_buffers
        self._nsteps = dwdp_size - 1  # ring steps

        # Events I OWN (created locally, exported to peers)
        # consume_ev[buf]: record after compute reads buf
        self._consume_ev: List[int] = [_new_ipc_event() for _ in range(num_buffers)]

        if mode == "push":
            # push_ev[peer][buf]: I record after writing into peer's buf
            self._push_ev: Dict[Tuple[int, int], int] = {}
            for peer in range(dwdp_size):
                if peer == dwdp_rank:
                    continue
                for b in range(num_buffers):
                    self._push_ev[(peer, b)] = _new_ipc_event()
        elif mode == "ring":
            # ring_push_ev[buf][step]: I record after ring step k into successor's buf
            self._ring_push_ev: List[List[int]] = [
                [_new_ipc_event() for _ in range(self._nsteps)]
                for _ in range(num_buffers)
            ]
        else:
            raise ValueError(f"IpcEventSet: unsupported mode '{mode}'")

        # Peer events (opened after exchange)
        # For push: peer_consume[peer][buf], peer_push[peer][buf]
        # For ring: succ_consume[buf], pred_push[buf][step]
        self._peer_consume: Dict[Tuple[int, int], int] = {}
        self._peer_push: Dict[Tuple[int, int], int] = {}
        self._succ_consume: List[Optional[int]] = [None] * num_buffers
        self._pred_push: List[List[Optional[int]]] = [
            [None] * self._nsteps for _ in range(num_buffers)
        ]

        # Optional GPU-side per-receiver semaphore (push mode only, opt-in).
        self._semaphore: Optional[PushSemaphoreSet] = None
        # Optional strict no-spin counter set (push mode only, opt-in). Takes
        # precedence over the semaphore when both env toggles are set.
        self._counters: Optional[PushCounterSet] = None

        # Exchange
        if group is not None:
            self._exchange(group)

        if mode == "push" and push_nospin_enabled():
            self._counters = PushCounterSet(
                dwdp_rank=dwdp_rank,
                dwdp_size=dwdp_size,
                num_buffers=num_buffers,
                device_id=torch.cuda.current_device(),
                group=group,
            )
            logger.info(
                f"IpcEventSet rank={dwdp_rank}: strict NO-SPIN push counters ENABLED "
                f"(receiver-clocked Latin-square, {num_buffers} buffers, 0 SM/host/lock)"
            )
        elif mode == "push" and push_semaphore_enabled():
            self._semaphore = PushSemaphoreSet(
                dwdp_rank=dwdp_rank,
                dwdp_size=dwdp_size,
                num_buffers=num_buffers,
                device_id=torch.cuda.current_device(),
                group=group,
            )
            logger.info(
                f"IpcEventSet rank={dwdp_rank}: GPU-side push semaphore ENABLED "
                f"(per-receiver atomicCAS lock, {num_buffers} buffers)"
            )

    def _exchange(self, group: dist.ProcessGroup) -> None:
        """All-gather event handles across ranks."""
        cpu_group = group.cpu_group

        # Build my export payload
        my_payload = {
            "consume": [_export_event(ev) for ev in self._consume_ev],
        }

        if self._mode == "push":
            # push_ev keyed by (target_peer, buf)
            push_dict = {}
            for (peer, buf), ev in self._push_ev.items():
                push_dict[f"{peer}_{buf}"] = _export_event(ev)
            my_payload["push"] = push_dict
        elif self._mode == "ring":
            # ring_push_ev[buf][step]
            ring_dict = {}
            for b in range(self._num_buffers):
                for k in range(self._nsteps):
                    ring_dict[f"{b}_{k}"] = _export_event(self._ring_push_ev[b][k])
            my_payload["ring_push"] = ring_dict

        all_payloads = [None] * self._dwdp_size
        dist.all_gather_object(all_payloads, my_payload, group=cpu_group)

        # Import peer events
        if self._mode == "push":
            self._import_push_events(all_payloads)
        elif self._mode == "ring":
            self._import_ring_events(all_payloads)

    def _import_push_events(self, all_payloads) -> None:
        """Import events for all2all push mode."""
        rank = self._dwdp_rank
        for peer in range(self._dwdp_size):
            if peer == rank:
                continue
            peer_payload = all_payloads[peer]
            # peer's consume events (I WAR-wait before writing peer's buf)
            for b in range(self._num_buffers):
                self._peer_consume[(peer, b)] = _import_event(
                    peer_payload["consume"][b]
                )
            # peer's push events targeted at ME (peer wrote my buf)
            # peer records push_ev[(rank, buf)] after writing into my buf
            for b in range(self._num_buffers):
                key = f"{rank}_{b}"
                if key in peer_payload["push"]:
                    self._peer_push[(peer, b)] = _import_event(
                        peer_payload["push"][key]
                    )

    def _import_ring_events(self, all_payloads) -> None:
        """Import events for ring push mode."""
        rank = self._dwdp_rank
        succ = (rank + 1) % self._dwdp_size
        pred = (rank - 1) % self._dwdp_size

        # Successor's consume events (I WAR-wait before writing succ's buf)
        succ_payload = all_payloads[succ]
        for b in range(self._num_buffers):
            self._succ_consume[b] = _import_event(succ_payload["consume"][b])

        # Predecessor's ring_push events (I forward-RAW and compute-RAW wait)
        pred_payload = all_payloads[pred]
        for b in range(self._num_buffers):
            for k in range(self._nsteps):
                key = f"{b}_{k}"
                self._pred_push[b][k] = _import_event(
                    pred_payload["ring_push"][key]
                )

    # --- Public API: record/wait helpers ---

    def pre_record_consume(self, stream: torch.cuda.Stream) -> None:
        """Pre-record consume events so first push doesn't stall."""
        for b in range(self._num_buffers):
            _check(
                cuda.cuEventRecord(self._consume_ev[b], int(stream.cuda_stream)),
                f"pre_record consume {b}",
            )

    def record_consume(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        """Record consume event after compute reads buf_idx."""
        _check(
            cuda.cuEventRecord(self._consume_ev[buf_idx], int(stream.cuda_stream)),
            f"record consume {buf_idx}",
        )

    # --- Push mode helpers ---

    @property
    def has_semaphore(self) -> bool:
        return self._semaphore is not None

    @property
    def has_counters(self) -> bool:
        """Strict no-spin counter path active (takes precedence over the semaphore)."""
        return self._counters is not None

    # --- No-spin counter path (push mode, opt-in) -----------------------------
    # These delegate to PushCounterSet; they raise if the counters are off (callers
    # must gate on has_counters). Kept on IpcEventSet so weight_manager_push talks to
    # one object regardless of which arbitration path is active.

    def counter_war_wait(
        self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream
    ) -> int:
        """WAR: wait peer consumed my previous generation; returns this push's gen."""
        return self._counters.war_wait(peer_rank, buf_idx, stream)

    def counter_admit_wait(
        self, peer_rank: int, buf_idx: int, phase: int, gen: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Invitation gate: wait peer's done counter admits my phase-k write."""
        self._counters.admit_wait(peer_rank, buf_idx, phase, gen, stream)

    def counter_signal_done(
        self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """RAW: bump peer's done counter after my copy is enqueued."""
        self._counters.signal_done(peer_rank, buf_idx, stream)

    def counter_wait_all_landed(
        self, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """RAW gate: wait all (N-1) senders' writes for my slot's generation landed."""
        self._counters.wait_all_landed(buf_idx, stream)

    def counter_publish_consume(
        self, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """WAR release: publish my compute consumed this generation of my slot."""
        self._counters.publish_consume(buf_idx, stream)

    def counter_prime_consume(self, stream: torch.cuda.Stream) -> None:
        """Pre-publish consume=0 for all slots (ordering anchor for first push)."""
        self._counters.prime_consume(stream)

    def acquire_peer_lock(
        self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """Semaphore: acquire peer's receive lock before writing its buf (no-op if off)."""
        if self._semaphore is not None:
            self._semaphore.acquire_peer(peer_rank, buf_idx, stream)

    def release_peer_lock(
        self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """Semaphore: release peer's receive lock after writing its buf (no-op if off)."""
        if self._semaphore is not None:
            self._semaphore.release_peer(peer_rank, buf_idx, stream)

    def wait_peer_consume(
        self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """WAR: wait peer's consume before overwriting peer's buf."""
        ev = self._peer_consume[(peer_rank, buf_idx)]
        _check(
            cuda.cuStreamWaitEvent(int(stream.cuda_stream), ev, 0),
            f"wait peer_consume r{peer_rank} b{buf_idx}",
        )

    def record_push(
        self, peer_rank: int, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """Record push event after writing into peer's buf."""
        ev = self._push_ev[(peer_rank, buf_idx)]
        _check(
            cuda.cuEventRecord(ev, int(stream.cuda_stream)),
            f"record push r{peer_rank} b{buf_idx}",
        )

    def wait_all_push(self, buf_idx: int, stream: torch.cuda.Stream) -> None:
        """RAW: wait all senders' push events for my buf before compute."""
        rank = self._dwdp_rank
        for peer in range(self._dwdp_size):
            if peer == rank:
                continue
            ev = self._peer_push[(peer, buf_idx)]
            _check(
                cuda.cuStreamWaitEvent(int(stream.cuda_stream), ev, 0),
                f"wait push r{peer} b{buf_idx}",
            )

    # --- Ring mode helpers ---

    def wait_succ_consume(
        self, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """WAR: wait successor's consume before writing successor's buf."""
        ev = self._succ_consume[buf_idx]
        _check(
            cuda.cuStreamWaitEvent(int(stream.cuda_stream), ev, 0),
            f"wait succ_consume b{buf_idx}",
        )

    def record_ring_push(
        self, buf_idx: int, step: int, stream: torch.cuda.Stream
    ) -> None:
        """Record ring push event after writing successor's buf at step k."""
        ev = self._ring_push_ev[buf_idx][step]
        _check(
            cuda.cuEventRecord(ev, int(stream.cuda_stream)),
            f"record ring_push b{buf_idx} k{step}",
        )

    def wait_pred_push(
        self, buf_idx: int, step: int, stream: torch.cuda.Stream
    ) -> None:
        """Forward-RAW: wait predecessor's push at step `step`."""
        ev = self._pred_push[buf_idx][step]
        _check(
            cuda.cuStreamWaitEvent(int(stream.cuda_stream), ev, 0),
            f"wait pred_push b{buf_idx} k{step}",
        )

    def wait_pred_last_push(
        self, buf_idx: int, stream: torch.cuda.Stream
    ) -> None:
        """Compute-RAW: wait predecessor's LAST ring push (all shards landed)."""
        last_step = self._nsteps - 1
        ev = self._pred_push[buf_idx][last_step]
        _check(
            cuda.cuStreamWaitEvent(int(stream.cuda_stream), ev, 0),
            f"wait pred_last_push b{buf_idx}",
        )

    def release(self) -> None:
        """Destroy owned events. Imported events are NOT destroyed (peers own them)."""
        if self._semaphore is not None:
            self._semaphore.release()
            self._semaphore = None
        if self._counters is not None:
            self._counters.release()
            self._counters = None
        for ev in self._consume_ev:
            cuda.cuEventDestroy(ev)
        if self._mode == "push":
            for ev in self._push_ev.values():
                cuda.cuEventDestroy(ev)
        elif self._mode == "ring":
            for buf_evs in self._ring_push_ev:
                for ev in buf_evs:
                    cuda.cuEventDestroy(ev)

