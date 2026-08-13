# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""Ring-push weight manager: store-and-forward through N-1 ring steps.

Topology: successor S=(rank+1)%N, predecessor P=(rank-1)%N.
Each layer is a ring all-gather of N-1 steps:
  Step 0: push my own home shard to successor
  Step k>=1: forward-RAW wait pred's push of step k-1, then push received shard to succ
WAR: wait successor's consume before writing any step.
Compute RAW: wait predecessor's LAST push (step N-2, in-order => all shards landed).
After compute: record consume_ev so predecessor may re-push next layer's data.

Reference: logs/nsys_capture/p2p_ring_4proc.py
"""

from __future__ import annotations

import bisect
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.moe.dwdp.ipc_events import IpcEventSet
from sglang.srt.layers.moe.dwdp.layout import PeerRanges
from sglang.srt.layers.moe.dwdp.weight_buffer import WeightBuffer

logger = logging.getLogger(__name__)

_XFER_LOG_INTERVAL_S = 20.0


class DWDPWeightManagerRing:
    """Ring-push weight manager — store-and-forward through ring successor."""

    def __init__(
        self,
        weight_buffer: WeightBuffer,
        peer_views: Dict[Tuple[int, int, str], torch.Tensor],
        ring_send_views: Dict[Tuple[int, int, str], List[Tuple[torch.Tensor, int, int]]],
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
        self._ring_send_views = ring_send_views
        self._ipc_events = ipc_events
        self._peer_ranges = peer_ranges
        self._moe_layer_indices = sorted(moe_layer_indices)
        self._moe_layer_set = set(self._moe_layer_indices)
        self._weight_names = list(weight_names)
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._transport = transport
        self._nsteps = dwdp_size - 1

        device = torch.device("cuda", weight_buffer.device_id)
        self._copy_stream = torch.cuda.Stream(device=device)

        # Pre-record consume events so predecessor's first ring push doesn't stall
        current = torch.cuda.current_stream(device)
        self._ipc_events.pre_record_consume(current)

        # xfer instrumentation
        self._xfer_bytes_by_layer: Dict[int, int] = {}
        self._xfer_bytes_total: int = 0
        self._xfer_prefetch_count: int = 0
        self._xfer_start_time: Optional[float] = None
        self._xfer_start_iso: Optional[str] = None
        self._xfer_last_log_time: float = 0.0
        self._xfer_full_pass_logged: bool = False

        logger.info(
            f"WeightManagerRing rank={dwdp_rank}/{dwdp_size}, nsteps={self._nsteps}, "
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
        """Sender+forwarder role: over N-1 ring steps write successor's buffer.

        Step k sends owner (rank-k)%N's shard. k=0 is my home shard; k>=1 forwards
        the shard predecessor pushed into my buffer at its step k-1.
        """
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)

        with torch.cuda.stream(self._copy_stream):
            # WAR: don't overwrite successor's buffer until its compute consumed it
            self._ipc_events.wait_succ_consume(buf_idx, self._copy_stream)

            layer_bytes = 0
            for k in range(self._nsteps):
                owner = (self._dwdp_rank - k) % self._dwdp_size

                if k >= 1:
                    # forward-RAW: my slot `owner` was filled by pred at its step k-1
                    self._ipc_events.wait_pred_push(
                        buf_idx, k - 1, self._copy_stream
                    )

                o_start, o_end = self._peer_ranges[owner]
                for name in self._weight_names:
                    key = (owner, layer_idx, name)
                    if key not in self._ring_send_views:
                        continue
                    src_full = self._src_full_tensor(layer_idx, name, owner)
                    for dst_tensor, overlap_start, overlap_end in self._ring_send_views[key]:
                        src = src_full[overlap_start - o_start : overlap_end - o_start]
                        dst_tensor.copy_(src)
                        n = overlap_end - overlap_start
                        per_expert_bytes = (
                            src_full.numel() // src_full.shape[0]
                            * src_full.element_size()
                        )
                        layer_bytes += n * per_expert_bytes

                # Record ring push for step k — successor forward/compute-waits it
                self._ipc_events.record_ring_push(buf_idx, k, self._copy_stream)

            self._record_xfer(layer_idx, layer_bytes)

    def _src_full_tensor(
        self, layer_idx: int, name: str, owner: int
    ) -> torch.Tensor:
        """Source of owner's shard: my composite buffer's owner-expert region.

        For owner==my rank it's my immutable home shard; for other owners it's the
        region predecessor forwarded into my buffer during earlier ring steps.
        Both live inside my composite full_tensor at [owner_start:owner_end].
        """
        o_start, o_end = self._peer_ranges[owner]
        full_t = self._weight_buffer.get_full_tensor(layer_idx, name)
        return full_t[o_start:o_end]

    def wait_prefetch(self, layer_idx: int) -> None:
        """Receiver role: compute-RAW wait predecessor's LAST ring push."""
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)
        self._ipc_events.wait_pred_last_push(buf_idx, compute_stream)

    def record_compute_and_prefetch_next(self, layer_idx: int) -> None:
        buf_idx = self._weight_buffer.buffer_index_for_layer(layer_idx)
        device = torch.device("cuda", self._weight_buffer.device_id)
        compute_stream = torch.cuda.current_stream(device)

        # Signal predecessor that my compute has consumed this buffer
        self._ipc_events.record_consume(buf_idx, compute_stream)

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
                f"[DWDP-xfer:ring] rank={self._dwdp_rank}/{self._dwdp_size} "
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
                f"[DWDP-xfer:ring:{tag}] rank={self._dwdp_rank}/{self._dwdp_size} "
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
            f"[DWDP-xfer:ring:{tag}] rank={self._dwdp_rank}/{self._dwdp_size} "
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
        self._ring_send_views.clear()
