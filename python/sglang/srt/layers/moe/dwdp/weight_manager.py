# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""Double-buffered async prefetch of peer expert weights into the composite VA."""

from __future__ import annotations

import bisect
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.moe.dwdp.checksum_probe import (
    probe_enabled,
    probe_layer_checksums,
)
from sglang.srt.layers.moe.dwdp.layout import PeerRanges, lookup_owner
from sglang.srt.layers.moe.dwdp.weight_buffer import WeightBuffer

logger = logging.getLogger(__name__)

# How often (seconds) to emit the running transfer-volume summary while
# prefetching. Host-side wall-clock check only; does not touch the GPU.
_XFER_LOG_INTERVAL_S = 20.0


class DWDPWeightManager:
    def __init__(
        self,
        weight_buffer: WeightBuffer,
        peer_views: Dict[Tuple[int, int, str], torch.Tensor],
        peer_ranges: PeerRanges,
        moe_layer_indices: List[int],
        weight_names: List[str],
        dwdp_rank: int,
        dwdp_size: int,
        transport=None,
    ) -> None:
        self._weight_buffer = weight_buffer
        self._peer_views = peer_views
        self._peer_ranges = peer_ranges
        self._moe_layer_indices = sorted(moe_layer_indices)
        self._moe_layer_set = set(self._moe_layer_indices)
        self._weight_names = list(weight_names)
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        # transport handles underpin the VA mappings; must outlive this manager
        self._transport = transport

        device = torch.device("cuda", weight_buffer.device_id)
        self._copy_stream = torch.cuda.Stream(device=device)

        self._prefetch_events: List[torch.cuda.Event] = [
            torch.cuda.Event() for _ in range(2)
        ]
        self._consume_events: List[torch.cuda.Event] = [
            torch.cuda.Event() for _ in range(2)
        ]

        # pre-record consume events so the first prefetch doesn't stall
        current = torch.cuda.current_stream(device)
        for ev in self._consume_events:
            ev.record(current)

        # ---- transfer-volume instrumentation (host-side, no GPU sync) --------
        # Bytes are computed from tensor metadata on the CPU as each copy is
        # *enqueued*, so this adds no synchronization to the copy hot path and
        # does not perturb the dedicated _copy_stream. Numbers therefore reflect
        # bytes SUBMITTED for NVLink P2P transfer, not bytes confirmed complete.
        self._xfer_bytes_by_layer: Dict[int, int] = {}
        self._xfer_bytes_total: int = 0
        self._xfer_prefetch_count: int = 0
        self._xfer_start_time: Optional[float] = None
        self._xfer_start_iso: Optional[str] = None
        self._xfer_last_log_time: float = 0.0
        self._xfer_full_pass_logged: bool = False

        logger.debug(
            f"WeightManager rank={dwdp_rank}/{dwdp_size}, "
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
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)

        with torch.cuda.stream(self._copy_stream):
            # WAR: wait for compute to finish reading this slot before overwriting
            self._copy_stream.wait_event(self._consume_events[buf_idx])

            self._prefetch_layer_per_slice(layer_idx)

            self._prefetch_events[buf_idx].record(self._copy_stream)

    def _prefetch_layer_per_slice(self, layer_idx: int) -> None:
        layer_bytes = 0
        for name in self._weight_names:
            remote_slices = self._weight_buffer.get_remote_slices(layer_idx, name)
            for dst_slice, expert_start, expert_end in remote_slices:
                cursor = expert_start
                dst_offset = 0
                while cursor < expert_end:
                    peer_rank = lookup_owner(cursor, self._peer_ranges)
                    peer_start, peer_end = self._peer_ranges[peer_rank]
                    local_offset = cursor - peer_start
                    chunk_end = min(expert_end, peer_end)
                    n = chunk_end - cursor

                    peer_key = (peer_rank, layer_idx, name)
                    src = self._peer_views[peer_key]
                    dst_slice[dst_offset : dst_offset + n].copy_(
                        src[local_offset : local_offset + n]
                    )
                    # host-side byte accounting: n experts * per-expert bytes.
                    # All operands are CPU tensor metadata (shape/dtype) — no
                    # kernel launch, no .item(), no synchronize().
                    per_expert_bytes = (
                        src.numel() // src.shape[0] * src.element_size()
                    )
                    layer_bytes += n * per_expert_bytes
                    dst_offset += n
                    cursor = chunk_end

        self._record_xfer(layer_idx, layer_bytes)

    def _record_xfer(self, layer_idx: int, nbytes: int) -> None:
        now = time.time()
        if self._xfer_start_time is None:
            self._xfer_start_time = now
            self._xfer_start_iso = datetime.now().isoformat(timespec="seconds")
            self._xfer_last_log_time = now
            logger.info(
                f"[DWDP-xfer] rank={self._dwdp_rank}/{self._dwdp_size} "
                f"measurement start @ {self._xfer_start_iso}"
            )

        self._xfer_bytes_by_layer[layer_idx] = (
            self._xfer_bytes_by_layer.get(layer_idx, 0) + nbytes
        )
        self._xfer_bytes_total += nbytes
        self._xfer_prefetch_count += 1

        # Emit a one-time per-layer breakdown as soon as every MoE layer has been
        # prefetched once (i.e. one full model pass), so we capture the per-layer
        # transfer volume of a single forward before values accumulate further.
        if not self._xfer_full_pass_logged and len(
            self._xfer_bytes_by_layer
        ) == len(self._moe_layer_indices):
            self._xfer_full_pass_logged = True
            self.log_transfer_stats(tag="first-full-pass")
            self._log_per_layer_breakdown()

        if now - self._xfer_last_log_time >= _XFER_LOG_INTERVAL_S:
            self._xfer_last_log_time = now
            self.log_transfer_stats(tag="periodic")

    def wait_prefetch(self, layer_idx: int) -> None:
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)
        compute_stream.wait_event(self._prefetch_events[buf_idx])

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
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)

        self._consume_events[buf_idx].record(compute_stream)

        # prefetch the layer 2 ahead — it reuses the same buffer slot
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

    def log_transfer_stats(self, tag: str = "summary") -> None:
        if self._xfer_start_time is None:
            logger.info(
                f"[DWDP-xfer:{tag}] rank={self._dwdp_rank}/{self._dwdp_size} "
                f"no prefetch transfers recorded yet"
            )
            return

        elapsed = max(time.time() - self._xfer_start_time, 1e-9)
        total_gb = self._xfer_bytes_total / 1e9
        # NOTE: this is a HOST-SIDE AVERAGE enqueue rate = bytes submitted /
        # wall-clock since first prefetch. It is NOT the NVLink hardware
        # bandwidth: the denominator includes compute-overlap and double-buffer
        # WAR stalls, and copies are async. Use nsys/dcgmi for true BW.
        host_avg_gbps = total_gb / elapsed
        n_layers = len(self._xfer_bytes_by_layer)
        per_call_mb = (
            (self._xfer_bytes_total / self._xfer_prefetch_count) / 1e6
            if self._xfer_prefetch_count
            else 0.0
        )

        logger.info(
            f"[DWDP-xfer:{tag}] rank={self._dwdp_rank}/{self._dwdp_size} "
            f"start={self._xfer_start_iso} elapsed={elapsed:.2f}s "
            f"prefetch_calls={self._xfer_prefetch_count} "
            f"layers_touched={n_layers} "
            f"total={total_gb:.3f}GB "
            f"per_prefetch_call={per_call_mb:.1f}MB "
            f"host_avg_submit_rate={host_avg_gbps:.2f}GB/s(not_NVLink_BW)"
        )

    def _log_per_layer_breakdown(self) -> None:
        if not self._xfer_bytes_by_layer:
            return
        parts = [
            f"L{li}={nb / 1e6:.1f}MB"
            for li, nb in sorted(self._xfer_bytes_by_layer.items())
        ]
        logger.info(
            f"[DWDP-xfer:per-layer] rank={self._dwdp_rank}/{self._dwdp_size} "
            + " ".join(parts)
        )

    def release(self) -> None:
        # emit the final transfer-volume summary before tearing down
        self.log_transfer_stats(tag="final")
        self._log_per_layer_breakdown()
        if self._weight_buffer is not None:
            self._weight_buffer.release()
            self._weight_buffer = None
        if self._transport is not None:
            self._transport.release()
            self._transport = None
        self._peer_views.clear()
