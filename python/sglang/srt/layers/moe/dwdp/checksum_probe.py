# Debug-only probe: byte-checksum expert weight tensors at consume time.
#
# SGLANG_DWDP_WEIGHT_CHECKSUM=<N> enables logging for the first N
# wait_prefetch gates (per rank). At each gate, after the RAW wait is
# enqueued, we synchronize the device and log a per-owner-region byte-sum
# for every expert weight tensor of the layer about to be consumed. Two
# transfer modes fed the same request sequence must produce identical
# checksum streams; a mismatch pinpoints (gate, layer, weight, owner).
#
# Costs a full device sync per gate -- NEVER enable in production runs.

from __future__ import annotations

import logging
import os
from typing import List

import torch

logger = logging.getLogger(__name__)

_LIMIT = int(os.getenv("SGLANG_DWDP_WEIGHT_CHECKSUM", "0"))


def probe_enabled() -> bool:
    return _LIMIT > 0


def probe_layer_checksums(
    weight_buffer,
    peer_ranges,
    weight_names: List[str],
    rank: int,
    gate_no: int,
    layer_idx: int,
) -> None:
    """Log per-owner byte-sums of layer_idx's full tensors. gate_no is 1-based."""
    if gate_no > _LIMIT:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    device = torch.device("cuda", weight_buffer.device_id)
    # Wait for the RAW gate (and everything else) so tensor bytes are exactly
    # what the upcoming GEMMs will read.
    torch.cuda.synchronize(device)

    sums = []
    labels = []
    for name in weight_names:
        full_t = weight_buffer.get_full_tensor(layer_idx, name)
        for owner, (start, end) in enumerate(peer_ranges):
            region = full_t[start:end]
            sums.append(region.view(torch.uint8).sum(dtype=torch.int64))
            labels.append(f"{name}[{owner}]")
    values = torch.stack(sums).tolist()
    body = " ".join(f"{lab}={val}" for lab, val in zip(labels, values))
    logger.info(
        f"[DWDP-cksum] rank={rank} gate={gate_no} layer={layer_idx} {body}"
    )
