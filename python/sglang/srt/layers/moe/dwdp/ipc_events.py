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
import mmap
import os
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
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
    """Strict no-spin push scheduling (SGLANG_DWDP_PUSH_NOSPIN=1).

    Device-gated pre-enqueued sending (NospinLanes): the main thread enqueues
    each generation's push up to `runway` generations ahead onto a dedicated
    per-peer lane stream, guarded by device-side waits on the receiver's
    monotonic counters (cons = consumed generation; done[sender] = landed
    generation per sender):
      * admit gate: the rotated Latin-square phase order admits me
        (in-degree <= 1 per receiver, conflict-free permutation rounds);
      * WAR gate: the receiver freed the ring slot this generation reuses
        (cons >= gen - war_gap, exact multi-slot wrap distances).
    Once enqueued, the ranks' lanes resolve each other entirely on the device —
    no host thread on the cross-rank critical path (a host sender thread
    deadlocked under the CUDA driver-lock convoy of concurrent JIT loads), and
    a receiver that stopped consuming parks only its own lane (the earlier
    single-egress inline variant deadlocked at tail-of-pass).

    Requires depth = SGLANG_DWDP_PUSH_RUNWAY + 1 receive slots (see push_runway).
    Measured on idle 4xGB200 (256MiB shard, prototype): 2.99x push NVLink BW
    with 5ms compute / 2.95x at 0-compute (runway=2) vs single-stream spin
    2.13x/2.26x. Takes precedence over SGLANG_DWDP_PUSH_SEMAPHORE when both
    are set. Off = the original event path, bitwise-unchanged. See
    weight_manager_push.NospinLanes.
    """
    return os.environ.get("SGLANG_DWDP_PUSH_NOSPIN", "0").lower() in (
        "1",
        "true",
        "yes",
    )


def push_runway() -> int:
    """Sender runway for the no-spin push path (SGLANG_DWDP_PUSH_RUNWAY, default 4).

    A sender may run at most `runway` generations ahead of a receiver's consume
    clock, so each receiver keeps depth = runway + 1 physical buffer slots (the
    generation being computed + runway in flight). RUNWAY=1 gives depth 2 — the
    same memory footprint as the default double buffer, but a shallower pipeline.
    Only read when push_nospin_enabled(); the default path always uses 2 slots.

    Default raised 2 -> 4 (depth 3 -> 5) for R2 NVLink-bandwidth tuning: at
    runway=2 the R1 steady state sat at next_gen == cons + war_gap (sender fully
    caught up to its WAR ceiling with only ~2 generations pre-enqueued on the
    device lane), so whenever the host sender's demand-clock poll / cons-mirror
    DtoH could not re-enqueue generation cons+war_gap+1 before the copy engine
    drained the queued work, the lane stream ran dry mid-layer and the wire
    idled -> ~40% link occupancy (385 GB/s vs the ~577 all2all-push microbench
    ceiling). A deeper runway keeps more device-gated copies queued so the copy
    engine releases them at compute speed (each gate reads the on-device cons
    word the compute stream writes, no host round-trip) instead of waiting on
    the host refill loop; it hides latency, it does not add bytes. Depth 5 costs
    +2 receive-buffer slots (~+9 GB/GPU, comfortably within the ~32 GB post-KV
    headroom on this box). Override with SGLANG_DWDP_PUSH_RUNWAY.

    R3 note: deeper runway alone did NOT lift bandwidth (R2 == R1 == 385 GB/s);
    the real underdrive was the per-receiver admit serialization, see
    push_admit_enabled(). Runway kept at 4.
    """
    return max(1, int(os.environ.get("SGLANG_DWDP_PUSH_RUNWAY", "4")))


def push_admit_enabled() -> bool:
    """Latin-square admit ordering between senders (SGLANG_DWDP_PUSH_ADMIT).

    DEFAULT OFF (R3). When on, each sender's lane, before writing generation g
    to a receiver, waits (cuStreamWaitValue32 on the other senders' done words
    at that receiver) for the rotated-phase predecessors to land — enforcing
    in-degree <= 1 per receiver, so the N-1 senders feeding one receiver write
    STRICTLY SEQUENTIALLY, one phase-round at a time.

    That serialization is what pinned the no-spin push path at ~385 GB/s / 40%
    link occupancy (R1 and R2 alike): a receiver's Rx port sees only one sender
    at a time, with a device round-trip bubble between phase-rounds while the
    next sender waits on the predecessor's done counter -> ~half duty cycle
    (385 ~= 770/2). The all2all-push microbench, with ALL senders writing a
    receiver concurrently (in-degree = N-1), reaches ~577 GB/s/dir (see
    docs/DWDP_NVLink带宽天花板实验.md §3.3) — above the 550 gate.

    Turning admit OFF is correctness-safe: each sender writes a DISJOINT expert
    range of the slot (no write-write overlap), the receiver's RAW gate
    (wait_all_landed) still blocks compute until EVERY sender's done[s] >= gen,
    and the per-sender WAR gate (war_guard, identical cons clock + gap array
    across senders) still prevents any sender from overwriting a slot the
    receiver has not consumed. No two senders ever write incompatible
    generations to the same slot, with or without the admit ordering. Removing
    it only drops cross-sender device waits (fewer sync points, no serialization
    bubble); it cannot introduce a deadlock the WAR/RAW loop did not already
    have. Set SGLANG_DWDP_PUSH_ADMIT=1 to restore the serialized ordering
    (debug / fallback). Only read on the no-spin push path.
    """
    return os.environ.get("SGLANG_DWDP_PUSH_ADMIT", "0").lower() in (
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


_COUNTER_STRIDE_WORDS = 16  # 64 B between control words (defeats false sharing)


class PushCounterSet:
    """Monotonic per-sender counters driving the no-spin push lanes.

    Each rank OWNS one control block of int32 words in device memory (exchanged
    via IPC mem handles), one word per 64 B stride:
      * word 0            : cons         — generation my compute has consumed
                                           (WAR release, receiver -> senders)
      * word 1 + sender   : done[sender] — generation whose payload from `sender`
                                           landed in my buffers (RAW publish)
    Every word has exactly ONE writer (the receiver writes cons, each sender
    writes only its own done word on the peer), so plain cuStreamWriteValue32
    suffices — this replaces the earlier per-slot aggregate counter and its
    atomicAdd_system bump kernel. The DEFAULT write flag fences prior payload
    copies before the counter update (RAW visibility). All counters are
    MONOTONIC for the process lifetime (never reset) so there is no
    cross-process reset-ordering race; the GEQ compare is wraparound-safe.

    Roles:
      * receiver (main thread, compute stream): wait_all_landed, publish_consume
      * sender (per-peer lane streams, device-gated): wait_peer_done (admit),
        war_guard (WAR), signal_done
    See push_nospin_enabled() and weight_manager_push.NospinLanes.

    Host-visible cons mirror: each rank additionally owns a 4 KiB /dev/shm
    file (page-locked via cuMemHostRegister). publish_consume enqueues a
    4-byte DtoH copy of the cons word into it, stream-ordered behind the
    device-word write. Peers mmap the file read-only, so the demand-clocked
    sender thread polls a peer's cons with a PLAIN CPU LOAD
    (peer_cons_host) — zero CUDA driver calls on the polling path. This is
    what lets the sender thread survive the driver-lock convoy that froze
    the FIX 7 snapshot()-polling thread (docs FIX 8 root cause 1): a stale
    (lower) read only delays sending — the monotonic device-side war_guard
    stays the correctness backstop.
    """

    def __init__(
        self,
        dwdp_rank: int,
        dwdp_size: int,
        device_id: int,
        group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._device_id = device_id
        self._debug = push_nospin_debug_enabled()
        self._num_words = 1 + dwdp_size

        dev = torch.device("cuda", device_id)
        # My control block (receiver role): zero-initialised (generations count
        # from 1). Keep the tensor alive for the process lifetime.
        self._ctrl = torch.zeros(
            self._num_words * _COUNTER_STRIDE_WORDS, dtype=torch.int32, device=dev
        )
        self._ctrl_ptr = int(self._ctrl.data_ptr())
        self._block_bytes = self._ctrl.numel() * 4

        # Pinned staging buffer + aux stream for host-side snapshots of PEER
        # blocks (debug/postmortem probe only; a few hundred bytes DtoH).
        self._snap = torch.zeros(
            self._num_words * _COUNTER_STRIDE_WORDS,
            dtype=torch.int32,
            pin_memory=True,
        )
        self._snap_ptr = int(self._snap.data_ptr())
        self._snap_view = self._snap.numpy()
        self._aux_stream = torch.cuda.Stream(device=dev)

        # Peer control block base pointers (opened after exchange).
        self._peer_ctrl: Dict[int, int] = {}
        self._open_cache: Dict[bytes, int] = {}

        # Host-visible cons mirror I OWN: a 4 KiB /dev/shm file, mmap'd
        # (page-aligned by construction) and page-locked so the DtoH mirror
        # copy in publish_consume is truly async. Peers attach read-only.
        self._mirror_path = (
            f"/dev/shm/dwdp_cons_r{dwdp_rank}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        )
        fd = os.open(self._mirror_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.ftruncate(fd, 4096)
        self._mirror_mmap = mmap.mmap(fd, 4096)
        os.close(fd)
        # from_buffer pins the mmap for the process lifetime (we never close it;
        # the fd is gone and unlink happens in release, so nothing leaks).
        self._mirror_cbuf = (ctypes.c_char * 4096).from_buffer(self._mirror_mmap)
        self._mirror_addr = ctypes.addressof(self._mirror_cbuf)
        _check(
            cuda.cuMemHostRegister(self._mirror_addr, 4096, 0),
            "cuMemHostRegister cons mirror",
        )
        # Peer mirrors (attached after exchange): plain-CPU-read int32 views.
        self._peer_mirror_mmaps: Dict[int, mmap.mmap] = {}
        self._peer_cons_view: Dict[int, "np.ndarray"] = {}
        # Raw exchange payloads, retained so the sender PROCESS can re-open
        # the peer control blocks / mirrors in its own context (the opened
        # pointers above are only valid in THIS process).
        self._peer_ctrl_payloads: Dict[int, Tuple[bytes, int]] = {}
        self._peer_mirror_paths: Dict[int, str] = {}

        if group is not None:
            self._exchange(group)

    @staticmethod
    def _cons_offset() -> int:
        return 0

    @staticmethod
    def _done_offset(sender_rank: int) -> int:
        return (1 + sender_rank) * _COUNTER_STRIDE_WORDS * 4

    def _exchange(self, group: dist.ProcessGroup) -> None:
        cpu_group = group.cpu_group
        my_payload = (
            _mem_handle_with_offset(self._ctrl_ptr),
            self._mirror_path,
        )
        all_payloads = [None] * self._dwdp_size
        dist.all_gather_object(all_payloads, my_payload, group=cpu_group)
        for peer in range(self._dwdp_size):
            if peer == self._dwdp_rank:
                continue
            mem_payload, mirror_path = all_payloads[peer]
            self._peer_ctrl_payloads[peer] = (bytes(mem_payload[0]), int(mem_payload[1]))
            self._peer_mirror_paths[peer] = mirror_path
            self._peer_ctrl[peer] = _open_mem_with_offset(
                mem_payload, self._open_cache
            )
            fd = os.open(mirror_path, os.O_RDONLY)
            m = mmap.mmap(fd, 4096, prot=mmap.PROT_READ)
            os.close(fd)
            self._peer_mirror_mmaps[peer] = m
            self._peer_cons_view[peer] = np.frombuffer(m, dtype=np.int32, count=1)

    # --- receiver role (main thread, compute stream) ---

    def wait_all_landed(self, gen: int, stream: torch.cuda.Stream) -> None:
        """RAW gate: block `stream` until every sender's generation-`gen` payload
        has landed in my buffers (done[sender] >= gen for all senders)."""
        if self._debug:
            logger.info(
                f"[nospin-debug] wait_all_landed rank={self._dwdp_rank} gen={gen}"
            )
        for sender in range(self._dwdp_size):
            if sender == self._dwdp_rank:
                continue
            _check(
                cuda.cuStreamWaitValue32(
                    int(stream.cuda_stream),
                    self._ctrl_ptr + self._done_offset(sender),
                    gen,
                    _WAIT_GEQ,
                ),
                f"wait_all_landed s{sender} g{gen}",
            )

    def publish_consume(self, gen: int, stream: torch.cuda.Stream) -> None:
        """WAR release: publish that my compute consumed generation `gen`, so
        senders may overwrite the ring slot it occupied. Also mirrors the cons
        word into my host-visible /dev/shm page (stream-ordered behind the
        device write) for the peers' sender threads to poll without any
        driver call."""
        if self._debug:
            logger.info(
                f"[nospin-debug] publish_consume rank={self._dwdp_rank} gen={gen}"
            )
        _check(
            cuda.cuStreamWriteValue32(
                int(stream.cuda_stream),
                self._ctrl_ptr + self._cons_offset(),
                gen,
                _WRITE_VALUE,
            ),
            f"publish_consume g{gen}",
        )
        _check(
            cuda.cuMemcpyDtoHAsync(
                self._mirror_addr,
                self._ctrl_ptr + self._cons_offset(),
                4,
                int(stream.cuda_stream),
            ),
            f"publish_consume mirror g{gen}",
        )

    def peer_cons_host(self, peer_rank: int) -> int:
        """Plain CPU load of `peer_rank`'s mirrored cons word — the sender
        thread's polling primitive. No driver call; may lag the device word
        (monotonic, so a stale read only delays sending, never over-admits)."""
        return int(self._peer_cons_view[peer_rank][0])

    def my_cons_host(self) -> int:
        """Plain CPU load of MY OWN mirror (diagnostics): shows how far the
        device actually executed publish_consume, independent of host
        run-ahead."""
        return int.from_bytes(bytes(self._mirror_cbuf[:4]), "little")

    # --- sender role (per-peer lane streams, device-gated) ---

    def snapshot(self, peer_rank: int) -> Tuple[int, List[int]]:
        """Host-side poll of `peer_rank`'s control block: returns (cons, done)
        with done indexed by sender rank. Not on any hot path anymore (the lanes
        gate on the device); kept as a debug/postmortem probe. Single caller at
        a time only (shared staging buffer)."""
        _check(
            cuda.cuMemcpyDtoHAsync(
                self._snap_ptr,
                self._peer_ctrl[peer_rank],
                self._block_bytes,
                int(self._aux_stream.cuda_stream),
            ),
            f"snapshot r{peer_rank}",
        )
        _check(
            cuda.cuStreamSynchronize(int(self._aux_stream.cuda_stream)),
            "snapshot sync",
        )
        cons = int(self._snap_view[0])
        done = [
            int(self._snap_view[(1 + s) * _COUNTER_STRIDE_WORDS])
            for s in range(self._dwdp_size)
        ]
        return cons, done

    def war_guard(
        self, peer_rank: int, threshold: int, stream: torch.cuda.Stream
    ) -> None:
        """Device-level WAR gate: block `stream` until peer cons >= threshold.
        Enqueued ahead of the payload copies on a per-peer lane stream; the
        DMA is ordered behind the receiver's consume entirely on the device."""
        if threshold <= 0:
            return
        _check(
            cuda.cuStreamWaitValue32(
                int(stream.cuda_stream),
                self._peer_ctrl[peer_rank] + self._cons_offset(),
                threshold,
                _WAIT_GEQ,
            ),
            f"war_guard r{peer_rank} t{threshold}",
        )

    def wait_peer_done(
        self, peer_rank: int, sender_rank: int, value: int, stream: torch.cuda.Stream
    ) -> None:
        """Device-level admit gate: block `stream` until `sender_rank`'s done
        word AT `peer_rank` reaches `value` (rotated Latin-square ordering of
        the senders feeding one receiver, resolved on the device)."""
        if value <= 0:
            return
        _check(
            cuda.cuStreamWaitValue32(
                int(stream.cuda_stream),
                self._peer_ctrl[peer_rank] + self._done_offset(sender_rank),
                value,
                _WAIT_GEQ,
            ),
            f"wait_peer_done r{peer_rank} s{sender_rank} v{value}",
        )

    def signal_done(
        self, peer_rank: int, gen: int, stream: torch.cuda.Stream
    ) -> None:
        """RAW publish: after my generation-`gen` payload copies are enqueued on
        `stream`, set MY done word on the peer to `gen` (the DEFAULT write flag
        fences the payload writes before the counter update)."""
        if self._debug:
            logger.info(
                f"[nospin-debug] signal_done rank={self._dwdp_rank} -> "
                f"peer={peer_rank} gen={gen}"
            )
        _check(
            cuda.cuStreamWriteValue32(
                int(stream.cuda_stream),
                self._peer_ctrl[peer_rank] + self._done_offset(self._dwdp_rank),
                gen,
                _WRITE_VALUE,
            ),
            f"signal_done r{peer_rank} g{gen}",
        )

    def release(self) -> None:
        for base in set(self._open_cache.values()):
            cuda.cuIpcCloseMemHandle(base)
        self._open_cache.clear()
        self._peer_ctrl.clear()
        # Cons mirror: unregister + unlink my /dev/shm page. The mmaps stay
        # open on purpose — the ctypes/numpy views pin them (closing would
        # raise BufferError) and the process is tearing down anyway; unlink
        # removes the name so nothing persists after exit.
        cuda.cuMemHostUnregister(self._mirror_addr)
        os.unlink(self._mirror_path)
        self._peer_cons_view.clear()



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
                device_id=torch.cuda.current_device(),
                group=group,
            )
            logger.info(
                f"IpcEventSet rank={dwdp_rank}: NO-SPIN push counters ENABLED "
                f"(per-sender monotonic words, device-gated lanes, "
                f"{num_buffers} ring slots)"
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

    @property
    def counters(self) -> "PushCounterSet":
        """The PushCounterSet backing the no-spin path. Callers gate on
        has_counters; the lanes and the receiver hooks drive it directly
        (see weight_manager_push)."""
        return self._counters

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

