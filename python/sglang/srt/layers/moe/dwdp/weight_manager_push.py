# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""All2all PUSH weight manager: sender writes its home shard into all peers' buffers.

Cross-rank WAR (star-shaped, no forwarding chain). Each iter:
  sender role: WAR-wait each peer's consume -> push my home shard -> record push_ev
  receiver role: RAW-wait all senders' push -> compute -> record consume_ev

No-spin path (SGLANG_DWDP_PUSH_NOSPIN=1), per the dwdp push scheme — the
transfer payload is the constant home shard loaded at link setup, so sending
is fully decoupled from this rank's forward:

  * SENDER = one persistent host thread per rank (NospinSenderThread). It
    follows each peer receiver's published cons counter (the demand clock,
    polled as a plain CPU load of the peer's host-visible mirror — zero
    driver calls) and keeps that peer's lane stream fed exactly as far as
    the WAR gaps allow. It never looks at local forward progress, so a busy
    rank's tail keeps being fed by idle peers' sender threads.
  * RECEIVER = no thread at all. wait_prefetch parks the N-1 per-sender
    done-word waits on a DEDICATED recv stream (queue-level
    cuStreamWaitValue), and the compute stream picks up one lightweight
    event dependency at the exact MoE point. An idle rank runs no forward,
    calls no hook, produces no wait.
  * The receive buffer is a ring of depth = SGLANG_DWDP_PUSH_RUNWAY + 1
    slots, layers statically bound to moe_order % depth; lane packets stay
    guarded on-device by Latin-square admit waits + a WAR wait as backstops
    (host pacing makes the WAR wait pre-satisfied at enqueue time).

The main-thread hooks reduce to queue-level counter ops: wait_prefetch waits
the per-sender done words (via the recv stream), record_compute publishes
the consume counter (device word + host mirror).

Reference: logs/nsys_capture/p2p_push_4proc.py (event path),
logs/nsys_capture/p2p_push_sender_thread.py (no-spin prototype)
"""

from __future__ import annotations

import bisect
import logging
import os
import pickle
import select
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import torch
from cuda.bindings import driver as cuda

from sglang.srt.layers.moe.dwdp.ipc_events import (
    IpcEventSet,
    PushCounterSet,
    push_admit_enabled,
    _check,
)
from sglang.srt.layers.moe.dwdp.checksum_probe import (
    probe_enabled,
    probe_layer_checksums,
)
from sglang.srt.layers.moe.dwdp.layout import PeerRanges, lookup_owner
from sglang.srt.layers.moe.dwdp.push_sender_proc import _compute_war_gaps
from sglang.srt.layers.moe.dwdp.weight_buffer import WeightBuffer

logger = logging.getLogger(__name__)

_XFER_LOG_INTERVAL_S = 20.0


class NospinLanes:
    """Per-peer push lane streams for the no-spin path (one set per rank).

    Each peer receiver gets a dedicated lane stream. The sender thread calls
    advance_demand(peer, cons) with the peer's freshly polled cons clock and
    the lane enqueues every generation the WAR gaps admit
    (cons >= gen - gap[(gen-1) % num_steps]), so nothing is submitted whose
    WAR condition is not already TRUE on the host — the device-side gates in
    _enqueue_gen (Latin-square admit via the other senders' done words at the
    receiver, in-degree <= 1 per receiver, then the WAR wait) are pure
    backstops. A lane can still briefly park on the admit gate when another
    sender's thread is behind; that self-resolves on the device because every
    sender thread paces on the SAME receiver clock. Per-peer streams mean a
    receiver that stopped consuming parks only its own lane.

    max_gen (tests only): hard cap on the generations a lane may enqueue, so
    a finite run can drain to quiescence before teardown. Production passes
    None (a server pushes for the process lifetime).

    Thread-safety: after the sender thread starts it is the ONLY caller of
    advance_demand; quiesced() is a GIL-atomic read usable from any thread.
    """

    def __init__(
        self,
        counters: PushCounterSet,
        dwdp_rank: int,
        dwdp_size: int,
        depth: int,
        num_steps: int,
        enqueue_payload: Callable[[int, int, torch.cuda.Stream], None],
        device_id: int,
        max_gen: Optional[int] = None,
    ) -> None:
        self._counters = counters
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._num_steps = num_steps
        self._enqueue_payload = enqueue_payload
        self._max_gen = max_gen

        self._gaps = _compute_war_gaps(num_steps, depth)
        # R3: default OFF -> senders write a receiver CONCURRENTLY (in-degree
        # N-1), the natural all2all-push pattern (~577 GB/s/dir). ON restores
        # the serialized Latin-square ordering. See push_admit_enabled().
        self._admit = push_admit_enabled()
        device = torch.device("cuda", device_id)
        self._order = [
            (dwdp_rank + k) % dwdp_size for k in range(1, dwdp_size)
        ]
        self._streams: Dict[int, torch.cuda.Stream] = {
            p: torch.cuda.Stream(device=device) for p in self._order
        }
        # Next generation to enqueue, per receiver (generations count from 1).
        self._next_gen: Dict[int, int] = {p: 1 for p in self._order}

    @property
    def peers(self) -> List[int]:
        return list(self._order)

    def _war_threshold(self, gen: int) -> int:
        return max(0, gen - self._gaps[(gen - 1) % self._num_steps])

    def _enqueue_gen(self, peer: int, gen: int) -> None:
        stream = self._streams[peer]
        # Admit gate (device): rotated Latin-square order at this receiver.
        # Phase of sender q at receiver p is (p-q)%N; senders with a smaller
        # phase must land generation g first, larger phases g-1. R3: OFF by
        # default so all senders write the receiver concurrently (in-degree
        # N-1); the RAW gate + per-sender WAR gate keep it correct regardless.
        if self._admit:
            my_phase = (peer - self._dwdp_rank) % self._dwdp_size
            for q in range(self._dwdp_size):
                if q == peer or q == self._dwdp_rank:
                    continue
                q_phase = (peer - q) % self._dwdp_size
                need = gen if q_phase < my_phase else gen - 1
                self._counters.wait_peer_done(peer, q, need, stream)
        # WAR gate (device): the receiver consumed enough to free the slot.
        self._counters.war_guard(peer, self._war_threshold(gen), stream)
        self._enqueue_payload(peer, gen, stream)
        self._counters.signal_done(peer, gen, stream)

    def advance_demand(self, peer: int, cons: int, limit: int = 16) -> int:
        """Feed `peer`'s lane as far as its demand clock `cons` admits.

        Enqueues generation g while cons >= g - gap[(g-1) % num_steps] (the
        exact WAR-safety condition — the device war_guard for g then waits on
        an already-satisfied value). cons=0 admits the initial runway
        (thresholds <= 0), so no separate priming step exists. `limit` bounds
        work per call so one peer cannot monopolize the sender thread.
        Returns the number of generations enqueued.
        """
        gen = self._next_gen[peer]
        n = 0
        while n < limit and (self._max_gen is None or gen <= self._max_gen):
            if cons < self._war_threshold(gen):
                break
            self._enqueue_gen(peer, gen)
            gen += 1
            n += 1
        self._next_gen[peer] = gen
        return n

    def quiesced(self) -> bool:
        """True once every lane has enqueued all generations up to max_gen
        (tests only; meaningless without a max_gen cap)."""
        if self._max_gen is None:
            return False
        return all(g > self._max_gen for g in self._next_gen.values())


class NospinSenderThread:
    """Persistent per-rank sender thread (the scheme's point 2).

    A daemon host thread that follows each peer receiver's demand clock and
    keeps that peer's lane stream refilled, fully decoupled from the local
    forward: the payload is the constant home shard loaded at link setup, so
    it can be copied at any time, and an idle rank's thread keeps feeding its
    busy peers (this is what breaks the FIX 8 tail-starvation deadlock).

    The polling primitive is counters.peer_cons_host — a plain CPU load of
    the peer's host-visible cons mirror, NO driver call — so the loop cannot
    be captured by the triton/DeepGEMM JIT driver-lock convoys that froze the
    FIX 7 sender thread (that design polled with blocking DtoH +
    cuStreamSynchronize). The only driver interaction left is the enqueue-only
    submission inside advance_demand, and host pacing guarantees each packet's
    WAR wait is already satisfied at submit time; a convoy can therefore delay
    feeding by at most the runway, never form a dependency cycle.
    """

    _IDLE_SLEEP_S = 50e-6

    def __init__(
        self,
        lanes: NospinLanes,
        counters: PushCounterSet,
        device_id: int,
        dwdp_rank: int,
    ) -> None:
        self._lanes = lanes
        self._counters = counters
        self._device_id = device_id
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"dwdp-push-sender-r{dwdp_rank}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        torch.cuda.set_device(self._device_id)
        peers = self._lanes.peers
        # Heartbeat: proves the thread is alive and shows per-peer demand
        # state. If heartbeats continue but next_gen doesn't move, the stall
        # is device-side (a parked gate); if they stop, this thread is
        # host-blocked. 0 disables.
        hb_every = float(os.environ.get("SGLANG_DWDP_SENDER_HB_S", "10"))
        hb_next = time.time() + hb_every if hb_every > 0 else float("inf")
        n_iter = 0
        while not self._stop_evt.is_set():
            n_iter += 1
            progressed = 0
            for peer in peers:
                cons = self._counters.peer_cons_host(peer)
                progressed += self._lanes.advance_demand(peer, cons)
            if time.time() >= hb_next:
                hb_next = time.time() + hb_every
                state = {
                    p: (
                        self._lanes._next_gen[p],
                        self._counters.peer_cons_host(p),
                    )
                    for p in peers
                }
                logger.info(
                    "[dwdp-sender-hb] iter=%d my_cons(dev)=%d peer:(next_gen,cons)=%s",
                    n_iter,
                    self._counters.my_cons_host(),
                    state,
                )
            if progressed == 0:
                # All demand satisfied; yield the core without a driver call.
                time.sleep(self._IDLE_SLEEP_S)

    def stop(self, timeout: float = 10.0) -> None:
        self._stop_evt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "DWDP nospin sender thread did not stop within %.1fs", timeout
                )


class DWDPWeightManagerPush:
    """All2all push weight manager — sender's copy engine writes remote buffers."""

    def __init__(
        self,
        weight_buffer: WeightBuffer,
        peer_views: Dict[Tuple[int, int, str], torch.Tensor],
        dst_write_views: Dict[Tuple[int, int, str], List[Tuple[torch.Tensor, int, int]]],
        ipc_events: IpcEventSet,
        peer_ranges: PeerRanges,
        moe_layer_indices: List[int],
        weight_names: List[str],
        dwdp_rank: int,
        dwdp_size: int,
        transport=None,
    ) -> None:
        self._weight_buffer = weight_buffer
        self._peer_views = peer_views
        self._dst_write_views = dst_write_views
        self._ipc_events = ipc_events
        self._peer_ranges = peer_ranges
        self._moe_layer_indices = sorted(moe_layer_indices)
        self._moe_layer_set = set(self._moe_layer_indices)
        self._weight_names = list(weight_names)
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._transport = transport

        device = torch.device("cuda", weight_buffer.device_id)
        self._copy_stream = torch.cuda.Stream(device=device)
        # No-spin receiver: the queue-level cuStreamWaitValue RAW waits park a
        # DEDICATED recv stream, never the compute stream. The compute stream
        # picks up the dependency through a lightweight event recorded after
        # the waits, exactly at the MoE point that actually needs the data —
        # run-ahead work already enqueued on the compute stream is not blocked
        # behind memop packets.
        self._recv_stream: Optional[torch.cuda.Stream] = None
        self._recv_ready_ev: Optional[torch.cuda.Event] = None

        # No-spin push (SGLANG_DWDP_PUSH_NOSPIN=1) takes precedence over the
        # semaphore: sending is delegated to NospinLanes (set up below, once
        # the home-shard range is known) and the main-thread hooks reduce
        # to counter waits/publishes. When the GPU-side receive semaphore is on
        # (and no-spin is off), each peer gets its own copy stream so senders
        # write whichever target they can lock first. Both off => single
        # copy_stream, fixed order (original path, unchanged).
        self._use_nospin = self._ipc_events.has_counters
        self._use_semaphore = self._ipc_events.has_semaphore
        self._peer_streams: Dict[int, torch.cuda.Stream] = {}
        if self._use_semaphore and not self._use_nospin:
            for peer_rank in range(dwdp_size):
                if peer_rank != dwdp_rank:
                    self._peer_streams[peer_rank] = torch.cuda.Stream(device=device)

        if not self._use_nospin:
            # Pre-record consume events so the first push doesn't stall. The
            # no-spin counters need no priming: they start at 0 and the first
            # generations' WAR thresholds are <= 0 (skipped).
            self._ipc_events.pre_record_consume(torch.cuda.current_stream(device))

        # xfer instrumentation (same as pull)
        self._xfer_bytes_by_layer: Dict[int, int] = {}
        self._xfer_bytes_total: int = 0
        self._xfer_prefetch_count: int = 0
        self._xfer_start_time: Optional[float] = None
        self._xfer_start_iso: Optional[str] = None
        self._xfer_last_log_time: float = 0.0
        self._xfer_full_pass_logged: bool = False

        # Precompute: for each layer, the list of (peer_rank, weight_name, my_home_shard,
        # dst_writable_view) tuples. My home shard is my own experts' data — the local
        # slice of my full_tensor at [local_start:local_end).
        # Under push, I always send my home shard (constant across iterations, but the
        # peer buffers may need refreshing after peer's compute consumed them).
        self._local_start = weight_buffer.local_start
        self._local_end = weight_buffer.local_end

        # No-spin: start the persistent demand-clocked SENDER. Everything the
        # sender touches is ready here: the counter blocks and cons mirrors
        # were exchanged in IpcEventSet's ctor (collective), dst_write_views
        # map peer buffers whose VAs are setup-time-fixed, and the payload is
        # the constant home shard — pushing may begin before peers finish the
        # rest of their setup.
        #
        # Default: a SEPARATE PROCESS with its own CUDA context
        # (push_sender_proc.py). An in-process thread shares this process's
        # context lock with the forward, so any mid-forward context-quiescing
        # driver call (empty_cache/cudaFree, triton first-launch cuModuleLoad)
        # blocks the sender and deadlocks the mesh cross-rank — observed live,
        # see push_sender_proc's docstring. SGLANG_DWDP_SENDER_IN_THREAD=1
        # keeps the old in-process thread (integration tests / debugging).
        self._lanes: Optional[NospinLanes] = None
        self._sender: Optional[NospinSenderThread] = None
        self._sender_proc: Optional[subprocess.Popen] = None
        if self._use_nospin:
            self._recv_gen = 0
            self._cons_gen = 0
            self._recv_stream = torch.cuda.Stream(device=device)
            self._recv_ready_ev = torch.cuda.Event()
            in_thread = os.environ.get(
                "SGLANG_DWDP_SENDER_IN_THREAD", "0"
            ).lower() in ("1", "true", "yes")
            if in_thread:
                self._push_plan, self._push_plan_bytes = self._build_push_plan()
                self._lanes = NospinLanes(
                    counters=self._ipc_events.counters,
                    dwdp_rank=dwdp_rank,
                    dwdp_size=dwdp_size,
                    depth=weight_buffer.num_slots,
                    num_steps=len(self._moe_layer_indices),
                    enqueue_payload=self._enqueue_push_payload,
                    device_id=weight_buffer.device_id,
                )
                self._sender = NospinSenderThread(
                    lanes=self._lanes,
                    counters=self._ipc_events.counters,
                    device_id=weight_buffer.device_id,
                    dwdp_rank=dwdp_rank,
                )
                self._sender.start()
            else:
                self._spawn_sender_proc()
            # Debug aid: yama ptrace_scope blocks py-spy here, so let
            # `kill -USR2 <scheduler pid>` dump every Python thread's stack
            # into the log (shows where a frozen thread is blocked).
            try:
                import faulthandler
                import signal as _signal

                faulthandler.register(
                    _signal.SIGUSR2, all_threads=True, chain=True
                )
            except (ImportError, ValueError, RuntimeError):
                pass  # not the main thread / unsupported platform

        logger.info(
            f"WeightManagerPush rank={dwdp_rank}/{dwdp_size}, "
            f"{len(moe_layer_indices)} MoE layers, weights={weight_names}"
            + (
                f", NO-SPIN demand-clocked sender "
                f"{'thread' if self._sender is not None else 'process'} "
                f"(depth={weight_buffer.num_slots})"
                if self._use_nospin
                else ""
            )
        )

    @property
    def weight_buffer(self) -> WeightBuffer:
        return self._weight_buffer

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._moe_layer_set

    def next_moe_layer(self, layer_idx: int) -> Optional[int]:
        pos = bisect.bisect_right(self._moe_layer_indices, layer_idx)
        if pos < len(self._moe_layer_indices):
            return self._moe_layer_indices[pos]
        return None

    def first_moe_layer(self) -> int:
        return self._moe_layer_indices[0]

    def prefetch_layer(self, layer_idx: int) -> None:
        """Sender role: for each peer, WAR-wait then push my home shard into peer's buf."""
        if self._use_nospin:
            # Sending is pre-enqueued on the NospinLanes streams (device-gated);
            # the per-layer prefetch hook never enqueues pushes.
            return

        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)

        if self._use_semaphore:
            layer_bytes = self._prefetch_layer_semaphore(layer_idx, buf_idx)
            self._record_xfer(layer_idx, layer_bytes)
            return

        with torch.cuda.stream(self._copy_stream):
            layer_bytes = 0
            for peer_rank in range(self._dwdp_size):
                if peer_rank == self._dwdp_rank:
                    continue

                # WAR: wait peer's consume for this buf before overwriting
                self._ipc_events.wait_peer_consume(
                    peer_rank, buf_idx, self._copy_stream
                )

                # Push each weight's home shard into the peer's writable slice
                layer_bytes += self._push_peer_weights(
                    peer_rank, layer_idx, self._copy_stream
                )

                # Record push event AFTER all copies to this peer are enqueued
                self._ipc_events.record_push(peer_rank, buf_idx, self._copy_stream)

            self._record_xfer(layer_idx, layer_bytes)

    def _prefetch_layer_semaphore(self, layer_idx: int, buf_idx: int) -> int:
        """Semaphore path: each peer on its own stream; acquire the peer's receive
        lock around the copy so a receiver has at most one concurrent writer, and
        senders proceed in whatever order they win locks (no fixed peer order)."""
        layer_bytes = 0
        for peer_rank in range(self._dwdp_size):
            if peer_rank == self._dwdp_rank:
                continue
            stream = self._peer_streams[peer_rank]
            with torch.cuda.stream(stream):
                # WAR: wait peer's compute consume before overwriting its buf
                self._ipc_events.wait_peer_consume(peer_rank, buf_idx, stream)
                # Acquire peer's receive semaphore (enforces <=1 writer/receiver)
                self._ipc_events.acquire_peer_lock(peer_rank, buf_idx, stream)
                layer_bytes += self._push_peer_weights(peer_rank, layer_idx, stream)
                # Release the lock, then signal RAW to the receiver
                self._ipc_events.release_peer_lock(peer_rank, buf_idx, stream)
                self._ipc_events.record_push(peer_rank, buf_idx, stream)
        return layer_bytes

    def _push_peer_weights(
        self, peer_rank: int, layer_idx: int, stream: torch.cuda.Stream
    ) -> int:
        """Copy my home shard for every weight into peer_rank's writable slices on
        `stream`. Returns bytes enqueued. Shared by the fixed and semaphore paths."""
        peer_bytes = 0
        for name in self._weight_names:
            key = (peer_rank, layer_idx, name)
            if key not in self._dst_write_views:
                continue
            dst_slices = self._dst_write_views[key]
            # My home shard is at full_tensor[local_start:local_end]
            full_t = self._weight_buffer.get_full_tensor(layer_idx, name)
            home_shard = full_t[self._local_start : self._local_end]

            for dst_tensor, overlap_start, overlap_end in dst_slices:
                # overlap is a subset of my home shard.
                s = overlap_start - self._local_start
                e = overlap_end - self._local_start
                dst_tensor.copy_(home_shard[s:e])
                n = e - s
                per_expert_bytes = (
                    home_shard.numel() // home_shard.shape[0]
                    * home_shard.element_size()
                )
                peer_bytes += n * per_expert_bytes
        return peer_bytes

    def _build_push_plan(
        self,
    ) -> Tuple[Dict[Tuple[int, int], List[Tuple[int, int, int]]], Dict[Tuple[int, int], int]]:
        """Expand every (peer, layer) push into raw (src_ptr, dst_ptr, nbytes)
        copies so the lane payload callback is pure cuMemcpyDtoDAsync — no
        torch dispatch or allocator traffic on the lane streams. Valid because
        all tensors involved have setup-time-fixed addresses (composite VA)."""
        plan: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
        plan_bytes: Dict[Tuple[int, int], int] = {}
        for peer_rank in range(self._dwdp_size):
            if peer_rank == self._dwdp_rank:
                continue
            for layer_idx in self._moe_layer_indices:
                entries: List[Tuple[int, int, int]] = []
                total = 0
                for name in self._weight_names:
                    key = (peer_rank, layer_idx, name)
                    if key not in self._dst_write_views:
                        continue
                    full_t = self._weight_buffer.get_full_tensor(layer_idx, name)
                    home_shard = full_t[self._local_start : self._local_end]
                    for dst_tensor, overlap_start, overlap_end in self._dst_write_views[
                        key
                    ]:
                        s = overlap_start - self._local_start
                        e = overlap_end - self._local_start
                        src_view = home_shard[s:e]
                        nbytes = src_view.numel() * src_view.element_size()
                        dst_bytes = dst_tensor.numel() * dst_tensor.element_size()
                        if nbytes != dst_bytes:
                            raise RuntimeError(
                                f"DWDP push plan size mismatch: peer={peer_rank} "
                                f"layer={layer_idx} {name} src={nbytes} dst={dst_bytes}"
                            )
                        entries.append(
                            (int(src_view.data_ptr()), int(dst_tensor.data_ptr()), nbytes)
                        )
                        total += nbytes
                plan[(peer_rank, layer_idx)] = entries
                plan_bytes[(peer_rank, layer_idx)] = total
        return plan, plan_bytes

    def _enqueue_push_payload(
        self, peer_rank: int, gen: int, stream: torch.cuda.Stream
    ) -> None:
        """Lane callback: enqueue generation `gen`'s copies to `peer_rank` on
        that peer's lane stream. Generation g carries MoE step (g-1) % num_steps."""
        layer_idx = self._moe_layer_indices[
            (gen - 1) % len(self._moe_layer_indices)
        ]
        sh = int(stream.cuda_stream)
        for src_ptr, dst_ptr, nbytes in self._push_plan[(peer_rank, layer_idx)]:
            _check(
                cuda.cuMemcpyDtoDAsync(dst_ptr, src_ptr, nbytes, sh),
                f"nospin push r{peer_rank} l{layer_idx}",
            )
        self._record_xfer(layer_idx, self._push_plan_bytes[(peer_rank, layer_idx)])

    def _build_sender_proc_spec(self) -> dict:
        """Everything the sender PROCESS needs to rebuild the copy plan and
        counters in ITS OWN CUDA context (see push_sender_proc.sender_main):
        fabric handle bytes for the peer buffer pages and my home-shard
        allocations, cuIpc payloads for the peer counter blocks, /dev/shm
        mirror paths, and the plan as (allocation, offset) pairs — the parent's
        raw VAs are meaningless in the child."""
        wb = self._weight_buffer
        tr = self._transport
        counters = self._ipc_events.counters
        fabric = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        depth = wb.num_slots
        if tr is None or tr.all_page_handles is None:
            raise RuntimeError(
                "DWDP no-spin sender process needs the transport's dst-buffer "
                "exchange (export_and_import_dst_buffers) to have run"
            )

        src_handles: Dict[Tuple[int, str], Tuple[bytes, int]] = {}

        def _src_handle(layer_idx: int, name: str) -> Tuple[int, str]:
            key = (layer_idx, name)
            if key not in src_handles:
                raw = tr.handle_set.get_handle(layer_idx, name)
                size = int(tr.handle_set.get_size(layer_idx, name))
                fh = _check(
                    cuda.cuMemExportToShareableHandle(raw, fabric, 0),
                    f"export src handle l{layer_idx} {name}",
                )
                src_handles[key] = (bytes(fh.data), size)
            return key

        plan: Dict[int, List[List[Tuple]]] = {}
        for peer_rank in range(self._dwdp_size):
            if peer_rank == self._dwdp_rank:
                continue
            steps: List[List[Tuple]] = []
            for layer_idx in self._moe_layer_indices:
                slot = wb.buffer_index_for_layer(layer_idx)
                va_base, va_size = tr.dst_slot_vas[(peer_rank, slot)]
                entries: List[Tuple] = []
                for name in self._weight_names:
                    key = (peer_rank, layer_idx, name)
                    if key not in self._dst_write_views:
                        continue
                    layout = wb._layouts[layer_idx][name]
                    full_t = wb.get_full_tensor(layer_idx, name)
                    home_shard = full_t[self._local_start : self._local_end]
                    expert_bytes = (
                        home_shard.numel()
                        // home_shard.shape[0]
                        * home_shard.element_size()
                    )
                    if expert_bytes != layout.expert_bytes:
                        raise RuntimeError(
                            f"DWDP sender spec: expert_bytes mismatch "
                            f"l{layer_idx} {name}: {expert_bytes} != "
                            f"{layout.expert_bytes}"
                        )
                    for dst_tensor, ov_start, ov_end in self._dst_write_views[key]:
                        s = ov_start - self._local_start
                        e = ov_end - self._local_start
                        nbytes = (e - s) * expert_bytes
                        dst_bytes = dst_tensor.numel() * dst_tensor.element_size()
                        if nbytes != dst_bytes:
                            raise RuntimeError(
                                f"DWDP sender spec size mismatch: peer={peer_rank} "
                                f"layer={layer_idx} {name} src={nbytes} dst={dst_bytes}"
                            )
                        # Home shard experts sit in the per-(layer,name) mnnvl
                        # allocation at data_offset (== local_start's byte
                        # offset within the handle; see weight_buffer layout).
                        src_off = layout.data_offset + s * expert_bytes
                        skey = _src_handle(layer_idx, name)
                        if src_off < 0 or src_off + nbytes > src_handles[skey][1]:
                            raise RuntimeError(
                                f"DWDP sender spec: src range out of handle: "
                                f"l{layer_idx} {name} off={src_off} n={nbytes} "
                                f"phys={src_handles[skey][1]}"
                            )
                        dst_off = int(dst_tensor.data_ptr()) - va_base
                        if dst_off < 0 or dst_off + nbytes > va_size:
                            raise RuntimeError(
                                f"DWDP sender spec: dst range out of slot map: "
                                f"peer={peer_rank} slot={slot} off={dst_off} "
                                f"n={nbytes} size={va_size}"
                            )
                        entries.append((skey, int(src_off), int(slot), int(dst_off), int(nbytes)))
                steps.append(entries)
            plan[peer_rank] = steps

        peer_slot_pages = {}
        for peer_rank in range(self._dwdp_size):
            if peer_rank == self._dwdp_rank:
                continue
            for slot in range(depth):
                pages = tr.all_page_handles[peer_rank][slot]
                if pages:
                    peer_slot_pages[(peer_rank, slot)] = list(pages)

        return {
            "dwdp_rank": self._dwdp_rank,
            "dwdp_size": self._dwdp_size,
            "device_id": wb.device_id,
            "depth": depth,
            "num_steps": len(self._moe_layer_indices),
            "hb_s": float(os.environ.get("SGLANG_DWDP_SENDER_HB_S", "10")),
            "parent_pid": os.getpid(),
            # R3: admit ordering OFF by default -> senders write a receiver
            # concurrently (see ipc_events.push_admit_enabled). Passed in the
            # spec because the child is sglang-import-free (cannot import the
            # helper, which pulls in torch).
            "admit": push_admit_enabled(),
            "page_size": tr.dst_page_size,
            "granularity": wb._granularity,
            "peer_slot_pages": peer_slot_pages,
            "src_handles": src_handles,
            "peer_ctrl": dict(counters._peer_ctrl_payloads),
            "peer_mirrors": dict(counters._peer_mirror_paths),
            "my_mirror": counters._mirror_path,
            "plan": plan,
        }

    def _spawn_sender_proc(self) -> None:
        spec = self._build_sender_proc_spec()
        proc_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "push_sender_proc.py"
        )
        ready_r, ready_w = os.pipe()
        try:
            # Run the FILE directly (not -m): the child imports only stdlib +
            # cuda.bindings — no torch, no sglang package chain.
            self._sender_proc = subprocess.Popen(
                [sys.executable, proc_path, str(ready_w)],
                stdin=subprocess.PIPE,
                pass_fds=(ready_w,),
                close_fds=True,
            )
        finally:
            os.close(ready_w)
        try:
            self._sender_proc.stdin.write(pickle.dumps(spec))
            self._sender_proc.stdin.close()
            # Fail fast if the child dies during setup, instead of parking
            # every peer's recv stream until their watchdogs fire.
            deadline = time.time() + 120.0
            got = b""
            while time.time() < deadline:
                r, _, _ = select.select([ready_r], [], [], 1.0)
                if r:
                    got = os.read(ready_r, 1)
                    break
                if self._sender_proc.poll() is not None:
                    break
            if got != b"R":
                raise RuntimeError(
                    f"DWDP no-spin sender process failed to start "
                    f"(exit={self._sender_proc.poll()}); see "
                    f"[dwdp-sender-proc r{self._dwdp_rank}] in the server log"
                )
            logger.info(
                "DWDP no-spin sender process started (pid=%d)",
                self._sender_proc.pid,
            )
        finally:
            os.close(ready_r)

    def _check_gen_layer(self, gen: int, layer_idx: int, what: str) -> None:
        """The monotonic-counter protocol requires generation g <-> MoE step
        (g-1) % num_steps to stay in lockstep (a partial/aborted pass would
        silently corrupt weights). Fail fast instead."""
        expected = self._moe_layer_indices[(gen - 1) % len(self._moe_layer_indices)]
        if layer_idx != expected:
            raise RuntimeError(
                f"DWDP no-spin generation/layer desync in {what}: gen={gen} "
                f"expects layer {expected}, got layer {layer_idx}. A forward "
                f"pass was likely aborted mid-way; SGLANG_DWDP_PUSH_NOSPIN "
                f"cannot recover from partial passes."
            )

    def wait_prefetch(self, layer_idx: int) -> None:
        """Receiver role: RAW-wait all senders' pushes for my buffer."""
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)
        if self._use_nospin:
            self._recv_gen += 1
            self._check_gen_layer(self._recv_gen, layer_idx, "wait_prefetch")
            # RAW gate on the dedicated recv stream: the N-1 per-sender
            # cuStreamWaitValue packets park recv_stream, and the compute
            # stream only waits the event recorded behind them. Reusing one
            # event is safe: record(gen) and wait(gen) are issued back-to-back
            # from this host thread, so every wait observes its own record.
            self._ipc_events.counters.wait_all_landed(
                self._recv_gen, self._recv_stream
            )
            self._recv_ready_ev.record(self._recv_stream)
            compute_stream.wait_event(self._recv_ready_ev)
        else:
            buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
            self._ipc_events.wait_all_push(buf_idx, compute_stream)

        if probe_enabled():
            self._cksum_gate = getattr(self, "_cksum_gate", 0) + 1
            probe_layer_checksums(
                self._weight_buffer,
                self._peer_ranges,
                self._weight_names,
                self._dwdp_rank,
                self._cksum_gate,
                layer_idx,
            )

    def record_compute_and_prefetch_next(self, layer_idx: int) -> None:
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)

        # Signal peers that my compute has consumed this buffer -> they may re-push
        if self._use_nospin:
            self._cons_gen += 1
            self._check_gen_layer(
                self._cons_gen, layer_idx, "record_compute_and_prefetch_next"
            )
            # WAR release: publish consume=gen — device word (for the lanes'
            # war_guard) + async DtoH into my host mirror, which every peer's
            # sender thread polls as its demand clock. Refilling is entirely
            # the sender threads' job; nothing more to do here.
            self._ipc_events.counters.publish_consume(self._cons_gen, compute_stream)
            return

        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        self._ipc_events.record_consume(buf_idx, compute_stream)

        # Prefetch the layer 2 ahead (same ping-pong slot)
        next_layer = self.next_moe_layer(layer_idx)
        if next_layer is not None:
            next_next = self.next_moe_layer(next_layer)
            if next_next is not None:
                self.prefetch_layer(next_next)

    def prefetch_first_layers(self) -> None:
        if self._use_nospin:
            # No priming needed: cons=0 already admits the initial runway
            # (WAR thresholds <= 0), so the sender thread starts feeding every
            # peer the moment it spins up in the ctor.
            return
        if len(self._moe_layer_indices) >= 1:
            self.prefetch_layer(self._moe_layer_indices[0])
        if len(self._moe_layer_indices) >= 2:
            self.prefetch_layer(self._moe_layer_indices[1])

    def _record_xfer(self, layer_idx: int, nbytes: int) -> None:
        now = time.time()
        if self._xfer_start_time is None:
            self._xfer_start_time = now
            self._xfer_start_iso = datetime.now().isoformat(timespec="seconds")
            self._xfer_last_log_time = now
            logger.info(
                f"[DWDP-xfer:push] rank={self._dwdp_rank}/{self._dwdp_size} "
                f"measurement start @ {self._xfer_start_iso}"
            )

        self._xfer_bytes_by_layer[layer_idx] = (
            self._xfer_bytes_by_layer.get(layer_idx, 0) + nbytes
        )
        self._xfer_bytes_total += nbytes
        self._xfer_prefetch_count += 1

        if not self._xfer_full_pass_logged and len(
            self._xfer_bytes_by_layer
        ) == len(self._moe_layer_indices):
            self._xfer_full_pass_logged = True
            self.log_transfer_stats(tag="first-full-pass")

        if now - self._xfer_last_log_time >= _XFER_LOG_INTERVAL_S:
            self._xfer_last_log_time = now
            self.log_transfer_stats(tag="periodic")

    def log_transfer_stats(self, tag: str = "summary") -> None:
        if self._xfer_start_time is None:
            logger.info(
                f"[DWDP-xfer:push:{tag}] rank={self._dwdp_rank}/{self._dwdp_size} "
                f"no prefetch transfers recorded yet"
            )
            return
        elapsed = max(time.time() - self._xfer_start_time, 1e-9)
        total_gb = self._xfer_bytes_total / 1e9
        host_avg_gbps = total_gb / elapsed
        n_layers = len(self._xfer_bytes_by_layer)
        per_call_mb = (
            (self._xfer_bytes_total / self._xfer_prefetch_count) / 1e6
            if self._xfer_prefetch_count
            else 0.0
        )
        logger.info(
            f"[DWDP-xfer:push:{tag}] rank={self._dwdp_rank}/{self._dwdp_size} "
            f"start={self._xfer_start_iso} elapsed={elapsed:.2f}s "
            f"prefetch_calls={self._xfer_prefetch_count} "
            f"layers_touched={n_layers} "
            f"total={total_gb:.3f}GB "
            f"per_prefetch_call={per_call_mb:.1f}MB "
            f"host_avg_submit_rate={host_avg_gbps:.2f}GB/s(not_NVLink_BW)"
        )

    def release(self) -> None:
        self.log_transfer_stats(tag="final")
        # Stop the sender BEFORE tearing down counters/buffers: it polls the
        # peer cons mirrors and submits copies against them.
        if self._sender is not None:
            self._sender.stop()
            self._sender = None
        if self._sender_proc is not None:
            self._sender_proc.terminate()
            try:
                self._sender_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._sender_proc.kill()
            self._sender_proc = None
        self._lanes = None
        if self._ipc_events is not None:
            self._ipc_events.release()
            self._ipc_events = None
        if self._weight_buffer is not None:
            self._weight_buffer.release()
            self._weight_buffer = None
        if self._transport is not None:
            self._transport.release()
            self._transport = None
        self._peer_views.clear()
        self._dst_write_views.clear()
