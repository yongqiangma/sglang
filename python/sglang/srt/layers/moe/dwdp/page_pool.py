# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""Double-buffered pool of local VMM pages backing the remote regions of the composite VA."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from sglang.srt.layers.moe.dwdp.vmm import (
    align_up,
    create_fabric_handle,
    create_local_handle,
    get_allocation_granularity,
    map_handle,
    release_handle,
)

logger = logging.getLogger(__name__)

DEFAULT_PAGE_SIZE_MULTIPLIER = 8


class PagePool:
    # local (non-fabric) handles avoid consuming NVLink routing table entries
    DEFAULT_PAGE_SIZE_MULTIPLIER = DEFAULT_PAGE_SIZE_MULTIPLIER

    def __init__(
        self,
        slot_sizes: List[int],
        device_id: int,
        granularity: Optional[int] = None,
        page_size: Optional[int] = None,
        shareable: bool = False,
    ):
        self._device_id = device_id
        self._granularity = granularity or get_allocation_granularity(device_id)
        self._shareable = shareable

        if page_size is None:
            self._page_size = self.DEFAULT_PAGE_SIZE_MULTIPLIER * self._granularity
        else:
            self._page_size = page_size

        self._slot_sizes = list(slot_sizes)
        self._slot_pages = [
            align_up(sz, self._page_size) // self._page_size for sz in slot_sizes
        ]

        # Both modes use per-page handles (one cuMemCreate per page):
        # pull mode: local (non-shareable) handles — no fabric routing table entries.
        # push/ring mode: fabric-shareable handles — peers can import and map them.
        # (Monolithic handles with sub-offset mapping are NOT supported on all drivers.)
        self._page_handles: List[List[int]] = []
        self._released = False

        create_fn = create_fabric_handle if shareable else create_local_handle
        kind_label = "fabric" if shareable else "local"
        for slot_idx, num_pages in enumerate(self._slot_pages):
            handles = []
            for _ in range(num_pages):
                h = create_fn(self._page_size, device_id)
                handles.append(h)
            self._page_handles.append(handles)
            logger.debug(
                f"PagePool slot {slot_idx}: {num_pages} {kind_label} pages × "
                f"{self._page_size} B"
            )

    @classmethod
    def create(
        cls,
        slot_sizes: List[int],
        device_id: int,
        page_size: Optional[int] = None,
        shareable: bool = False,
    ) -> PagePool:
        return cls(slot_sizes, device_id, page_size=page_size, shareable=shareable)

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def shareable(self) -> bool:
        return self._shareable

    @property
    def num_slots(self) -> int:
        return len(self._slot_pages)

    def num_pages(self, slot: int) -> int:
        return self._slot_pages[slot]

    def slot_size(self, slot: int) -> int:
        return self._slot_sizes[slot]

    def slot_bytes(self, slot: int) -> int:
        """Page-aligned physical size of a slot (== monolithic handle size)."""
        return self._slot_pages[slot] * self._page_size

    def page_handle(self, slot: int, page_idx: int) -> int:
        """Individual page handle at the given index within a slot."""
        return self._page_handles[slot][page_idx]

    def map_pages(
        self,
        slot: int,
        va_start: int,
        size: int,
        page_offset: int = 0,
    ) -> List[Tuple[int, int]]:
        # does NOT call set_access; caller must set access on the whole composite VA
        aligned_size = align_up(size, self._page_size)
        num_pages_needed = aligned_size // self._page_size

        mappings = []
        for i in range(num_pages_needed):
            va = va_start + i * self._page_size
            handle = self._page_handles[slot][page_offset + i]
            map_handle(va, self._page_size, handle, offset=0)
            mappings.append((va, self._page_size))
        return mappings

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for handles in self._page_handles:
            for h in handles:
                release_handle(h)
        self._page_handles = []


def compute_slot_sizes(
    layouts: Dict[int, Dict[str, PageAlignedLayout]],  # noqa: F821
    buffer_slot_assignments: Dict[int, int],
    num_slots: int = 2,
) -> List[int]:
    slot_sizes = [0] * num_slots
    for layer_idx, weight_layouts in layouts.items():
        slot = buffer_slot_assignments.get(layer_idx, layer_idx % num_slots)
        total = sum(lo.pre_size + lo.post_size for lo in weight_layouts.values())
        slot_sizes[slot] = max(slot_sizes[slot], total)
    return slot_sizes
