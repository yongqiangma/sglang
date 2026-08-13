# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""All2all PUSH weight manager: sender writes its home shard into all peers' buffers.

Cross-rank WAR (star-shaped, no forwarding chain). Each iter:
  sender role: WAR-wait each peer's consume -> push my home shard -> record push_ev
  receiver role: RAW-wait all senders' push -> compute -> record consume_ev

Reference: logs/nsys_capture/p2p_push_4proc.py
"""

from __future__ import annotations

import bisect
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.moe.dwdp.ipc_events import IpcEventSet
from sglang.srt.layers.moe.dwdp.layout import PeerRanges, lookup_owner
from sglang.srt.layers.moe.dwdp.weight_buffer import WeightBuffer

logger = logging.getLogger(__name__)

_XFER_LOG_INTERVAL_S = 20.0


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

        # Strict no-spin arbitration (SGLANG_DWDP_PUSH_NOSPIN=1) takes precedence over
        # the semaphore. It uses a SINGLE egress stream (out-degree<=1) plus a fixed
        # rotated Latin-square phase order, and admits each write via the receiver's
        # monotonic "done" counter (in-degree<=1) — zero lock, spin, or host round-trip.
        # When the GPU-side receive semaphore is on (and no-spin is off), each peer gets
        # its own copy stream so senders write whichever target they can lock first.
        # Both off => single copy_stream, fixed order (original path, unchanged).
        self._use_nospin = self._ipc_events.has_counters
        self._use_semaphore = self._ipc_events.has_semaphore
        self._peer_streams: Dict[int, torch.cuda.Stream] = {}
        if self._use_semaphore and not self._use_nospin:
            for peer_rank in range(dwdp_size):
                if peer_rank != dwdp_rank:
                    self._peer_streams[peer_rank] = torch.cuda.Stream(device=device)

        # No-spin egress order: my rotated Latin-square targets. Enumerating this list
        # 1-based gives each target its global phase k, so peer (dwdp_rank+k)%dwdp_size
        # is my phase-k write (the receiver admits writers in strictly increasing phase).
        self._nospin_order: List[int] = [
            (dwdp_rank + k) % dwdp_size for k in range(1, dwdp_size)
        ]

        # Pre-record consume events on current stream so first push doesn't stall.
        current = torch.cuda.current_stream(device)
        if self._use_nospin:
            self._ipc_events.counter_prime_consume(current)
        else:
            self._ipc_events.pre_record_consume(current)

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

        logger.info(
            f"WeightManagerPush rank={dwdp_rank}/{dwdp_size}, "
            f"{len(moe_layer_indices)} MoE layers, weights={weight_names}"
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
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)

        if self._use_nospin:
            layer_bytes = self._prefetch_layer_nospin(layer_idx, buf_idx)
            self._record_xfer(layer_idx, layer_bytes)
            return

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

    def _prefetch_layer_nospin(self, layer_idx: int, buf_idx: int) -> int:
        """Strict no-spin path: one egress stream, fixed rotated Latin-square order.
        Each phase-k write to peer p (1) WAR-waits peer's consume of my prior gen,
        (2) parks on peer's done counter until the phase-(k-1) writer of this gen
        landed (the receiver's "invitation"), (3) DMAs my shard, (4) bumps peer's done.
        No lock, no device spin, no host round-trip: losers wait at queue level.

        Correctness relies on the sender's push generation and the receiver's consume
        generation staying in lockstep — guaranteed because every pushed layer is
        consumed within the same forward pass (prefetch is only 2 layers ahead) and each
        pass processes the same MoE-layer set. A partial/aborted pass that pushes without
        a matching consume would desync the monotonic counters; the default (nospin OFF)
        event path is edge-triggered and has no such assumption."""
        layer_bytes = 0
        with torch.cuda.stream(self._copy_stream):
            for phase, peer_rank in enumerate(self._nospin_order, start=1):
                # WAR: peer consumed my previous generation of this buf? Advances and
                # returns the generation this push writes.
                gen = self._ipc_events.counter_war_wait(
                    peer_rank, buf_idx, self._copy_stream
                )
                # Invitation gate: peer's done shows the phase-(k-1) writer landed.
                self._ipc_events.counter_admit_wait(
                    peer_rank, buf_idx, phase, gen, self._copy_stream
                )
                layer_bytes += self._push_peer_weights(
                    peer_rank, layer_idx, self._copy_stream
                )
                # RAW: bump peer's done counter after copies are enqueued.
                self._ipc_events.counter_signal_done(
                    peer_rank, buf_idx, self._copy_stream
                )
        return layer_bytes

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

    def wait_prefetch(self, layer_idx: int) -> None:
        """Receiver role: RAW-wait all senders' pushes for my buffer."""
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)
        if self._use_nospin:
            # RAW gate on the monotonic done counter (all N-1 shards of this gen landed).
            self._ipc_events.counter_wait_all_landed(buf_idx, compute_stream)
        else:
            self._ipc_events.wait_all_push(buf_idx, compute_stream)

    def record_compute_and_prefetch_next(self, layer_idx: int) -> None:
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)

        # Signal peers that my compute has consumed this buffer -> they may re-push
        if self._use_nospin:
            # WAR release: publish consume=gen on the monotonic cons counter.
            self._ipc_events.counter_publish_consume(buf_idx, compute_stream)
        else:
            self._ipc_events.record_consume(buf_idx, compute_stream)

        # Prefetch the layer 2 ahead (same ping-pong slot)
        next_layer = self.next_moe_layer(layer_idx)
        if next_layer is not None:
            next_next = self.next_moe_layer(next_layer)
            if next_next is not None:
                self.prefetch_layer(next_next)

    def prefetch_first_layers(self) -> None:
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
