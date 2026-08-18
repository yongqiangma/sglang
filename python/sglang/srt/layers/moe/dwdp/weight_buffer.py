# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""Composite VA presenting a contiguous full-expert weight tensor per (layer, weight)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.moe.dwdp.layout import (
    EdgeInfo,
    LayerWeightSpecs,
    MnnvlHandleSet,
    PageAlignedLayout,
)
from sglang.srt.layers.moe.dwdp.page_pool import PagePool, compute_slot_sizes
from sglang.srt.layers.moe.dwdp.vmm import (
    free_va,
    get_allocation_granularity,
    map_handle,
    reserve_va,
    set_access,
    tensor_from_ptr,
    unmap_va,
)

logger = logging.getLogger(__name__)


class WeightBuffer:
    def __init__(
        self,
        layer_weight_specs: LayerWeightSpecs,
        handles: MnnvlHandleSet,
        local_start: int,
        local_end: int,
        dwdp_size: int,
        device_id: int,
        num_slots: int = 2,
    ):
        self._layer_weight_specs = layer_weight_specs
        self._handles = handles
        self._local_start = local_start
        self._local_end = local_end
        self._dwdp_size = dwdp_size
        self._device_id = device_id
        self._num_slots = num_slots
        self._granularity = get_allocation_granularity(device_id)
        self._pool_page_size = PagePool.DEFAULT_PAGE_SIZE_MULTIPLIER * self._granularity
        self._page_pool: Optional[PagePool] = None
        self._moe_layer_indices = sorted(layer_weight_specs.keys())
        self._layouts: Dict[int, Dict[str, PageAlignedLayout]] = {}
        self._tensors: Dict[int, Dict[str, torch.Tensor]] = {}
        self._remote_slices: Dict[
            int, Dict[str, List[Tuple[torch.Tensor, int, int]]]
        ] = {}
        # push/ring: pool byte offset (within a ping-pong slot) for each remote slice,
        # aligned index-for-index with _remote_slices. Lets a peer locate where its
        # shard should be written inside THIS rank's composite buffer.
        self._remote_slice_pool_bytes: Dict[int, Dict[str, List[int]]] = {}
        self._mappings: Dict[int, List[Tuple[int, int]]] = {}
        self._va_regions: Dict[int, List[Tuple[int, int]]] = {}
        self._released = False

    @classmethod
    def create(
        cls,
        layer_weight_specs: LayerWeightSpecs,
        handles: MnnvlHandleSet,
        local_start: int,
        local_end: int,
        dwdp_size: int,
        device_id: int,
        shareable: bool = False,
        num_slots: int = 2,
    ) -> WeightBuffer:
        buf = cls(
            layer_weight_specs,
            handles,
            local_start,
            local_end,
            dwdp_size,
            device_id,
            num_slots=num_slots,
        )
        for li, ws in layer_weight_specs.items():
            buf._layouts[li] = {}
            for name, spec in ws.items():
                buf._layouts[li][name] = PageAlignedLayout.compute(
                    expert_bytes=spec.expert_bytes,
                    num_experts=spec.num_experts,
                    local_start=local_start,
                    local_end=local_end,
                    granularity=buf._granularity,
                    handle_phys_size=handles.get_size(li, name),
                    pool_granularity=buf._pool_page_size,
                )

        assignments = {li: buf.buffer_index_for_layer(li) for li in layer_weight_specs}
        slot_sizes = compute_slot_sizes(buf._layouts, assignments, num_slots=num_slots)
        buf._page_pool = PagePool.create(
            slot_sizes, device_id, page_size=buf._pool_page_size, shareable=shareable
        )

        for li in buf._moe_layer_indices:
            buf._setup_layer(li)

        logger.debug(
            f"WeightBuffer created for {len(buf._moe_layer_indices)} layers, "
            f"local [{local_start}, {local_end})"
        )
        return buf

    def _setup_layer(self, layer_idx: int) -> None:
        weight_layouts = self._layouts[layer_idx]
        weight_specs = self._layer_weight_specs[layer_idx]
        buf_slot = self.buffer_index_for_layer(layer_idx)

        self._tensors[layer_idx] = {}
        self._remote_slices[layer_idx] = {}
        self._remote_slice_pool_bytes[layer_idx] = {}
        self._mappings[layer_idx] = []
        self._va_regions[layer_idx] = []

        page_pool_offset = 0

        for name, layout in weight_layouts.items():
            spec = weight_specs[name]
            handle = self._handles.get_handle(layer_idx, name)

            va_base = reserve_va(layout.total_size, self._granularity)
            self._va_regions[layer_idx].append((va_base, layout.total_size))
            all_maps = self._mappings[layer_idx]

            pre_page_offset = page_pool_offset
            if layout.pre_size > 0:
                pre_maps = self._page_pool.map_pages(
                    slot=buf_slot,
                    va_start=va_base,
                    size=layout.pre_size,
                    page_offset=page_pool_offset,
                )
                all_maps.extend(pre_maps)
                page_pool_offset += layout.pre_pages

            mnnvl_va = va_base + layout.pre_size
            map_handle(mnnvl_va, layout.mnnvl_size, handle, offset=0)
            all_maps.append((mnnvl_va, layout.mnnvl_size))

            post_page_offset = page_pool_offset
            if layout.post_size > 0:
                post_va = mnnvl_va + layout.mnnvl_size
                post_maps = self._page_pool.map_pages(
                    slot=buf_slot,
                    va_start=post_va,
                    size=layout.post_size,
                    page_offset=page_pool_offset,
                )
                all_maps.extend(post_maps)
                page_pool_offset += layout.post_pages

            set_access(va_base, layout.total_size, self._device_id)

            tensor_start = va_base + layout.pre_padding
            full_tensor = tensor_from_ptr(
                ptr=tensor_start,
                shape=spec.full_shape,
                dtype=spec.dtype,
                device_id=self._device_id,
            )

            self._tensors[layer_idx][name] = full_tensor

            page_size = self._pool_page_size
            slices = []
            pool_bytes = []
            if self._local_start > 0:
                slices.append((full_tensor[: self._local_start], 0, self._local_start))
                # experts [0, local_start) live in the pre region at VA offset
                # pre_padding; that maps to pool byte pre_page_offset*page_size +
                # pre_padding. Requires leading_edge == 0 (no expert straddles the
                # pre/mnnvl boundary), which holds when expert_bytes is a multiple
                # of the allocation granularity.
                if layout.leading_edge != 0:
                    raise RuntimeError(
                        f"DWDP push/ring requires page-aligned experts: layer "
                        f"{layer_idx} {name} has leading_edge={layout.leading_edge}"
                    )
                pool_bytes.append(pre_page_offset * page_size + layout.pre_padding)
            if self._local_end < spec.num_experts:
                slices.append(
                    (full_tensor[self._local_end :], self._local_end, spec.num_experts)
                )
                # experts [local_end, num_experts) start exactly at the post region
                # base when trailing_edge == 0.
                if layout.trailing_edge != 0:
                    raise RuntimeError(
                        f"DWDP push/ring requires page-aligned experts: layer "
                        f"{layer_idx} {name} has trailing_edge={layout.trailing_edge}"
                    )
                pool_bytes.append(post_page_offset * page_size)
            self._remote_slices[layer_idx][name] = slices
            self._remote_slice_pool_bytes[layer_idx][name] = pool_bytes

    def get_full_tensor(self, layer_idx: int, name: str) -> torch.Tensor:
        return self._tensors[layer_idx][name]

    def get_remote_slices(
        self, layer_idx: int, name: str
    ) -> List[Tuple[torch.Tensor, int, int]]:
        return self._remote_slices[layer_idx][name]

    def get_remote_slice_pool_bytes(self, layer_idx: int, name: str) -> List[int]:
        """Pool byte offsets for each remote slice (push/ring modes).

        Aligned index-for-index with get_remote_slices() — the i-th slice in that
        list starts at self.get_remote_slice_pool_bytes(...)[i] bytes into the
        ping-pong slot for this layer.
        """
        return self._remote_slice_pool_bytes[layer_idx][name]

    def slot_bytes(self, layer_idx: int) -> int:
        """Page-aligned size of the ping-pong slot for this layer."""
        return self._page_pool.slot_bytes(self.buffer_index_for_layer(layer_idx))

    def get_edge_info(self, layer_idx: int, name: str) -> EdgeInfo:
        return self._layouts[layer_idx][name].get_edge_info()

    def get_layout(self, layer_idx: int, name: str) -> PageAlignedLayout:
        return self._layouts[layer_idx][name]

    @property
    def layer_indices(self) -> List[int]:
        return list(self._moe_layer_indices)

    @property
    def local_start(self) -> int:
        return self._local_start

    @property
    def local_end(self) -> int:
        return self._local_end

    @property
    def device_id(self) -> int:
        return self._device_id

    def weight_names(self, layer_idx: int) -> List[str]:
        return list(self._layer_weight_specs[layer_idx].keys())

    @property
    def num_slots(self) -> int:
        """Number of physical buffer slots (2 = classic double buffer; the no-spin
        push path uses runway + 1 so senders can run ahead of the consume clock)."""
        return self._num_slots

    def buffer_index_for_layer(self, layer_idx: int) -> int:
        if layer_idx in self._moe_layer_indices:
            return self._moe_layer_indices.index(layer_idx) % self._num_slots
        return layer_idx % self._num_slots

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for li, maps in self._mappings.items():
            for va, sz in maps:
                unmap_va(va, sz)
        for li, regions in self._va_regions.items():
            for va, sz in regions:
                free_va(va, sz)
        self._mappings.clear()
        self._va_regions.clear()
        self._tensors.clear()
        self._remote_slices.clear()
        if self._page_pool is not None:
            self._page_pool.release()
            self._page_pool = None
