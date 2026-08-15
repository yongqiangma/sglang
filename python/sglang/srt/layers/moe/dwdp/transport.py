# Adapted from NVIDIA TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
"""Cross-rank expert weight handle exchange (FABRIC or POSIX fd) and peer view import."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda

from sglang.srt.distributed.device_communicators.vmm_utils import (
    check_drv,
    exchange_posix_fds,
    export_shareable_handles,
    import_peer_handle,
)
from sglang.srt.layers.moe.dwdp.layout import (
    DwdpExpertLayout,
    LayerWeightSpecs,
    MnnvlHandleSet,
)
from sglang.srt.layers.moe.dwdp.vmm import (
    align_down,
    align_up,
    create_fabric_handle,
    free_va,
    get_allocation_granularity,
    map_handle,
    release_handle,
    reserve_va,
    set_access,
    tensor_from_ptr,
    unmap_va,
)

logger = logging.getLogger(__name__)


def _close_fds(fds) -> None:
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass


def _copy_local_weights_to_handles(
    sorted_keys: List[Tuple[int, str]],
    local_params: Dict[Tuple[int, str], torch.Tensor],
    layer_weight_specs: LayerWeightSpecs,
    layout: DwdpExpertLayout,
    device_id: int,
) -> Tuple[Dict[Tuple[int, str], int], Dict[Tuple[int, str], int]]:
    granularity = get_allocation_granularity(device_id)
    handles: Dict[Tuple[int, str], int] = {}
    sizes: Dict[Tuple[int, str], int] = {}

    for layer_idx, name in sorted_keys:
        param = local_params[(layer_idx, name)]
        spec = layer_weight_specs[layer_idx][name]

        local_start_bytes = layout.local_expert_start * spec.expert_bytes
        local_end_bytes = layout.local_expert_end * spec.expert_bytes
        page_start = align_down(local_start_bytes, granularity)
        page_end = align_up(local_end_bytes, granularity)
        phys_size = page_end - page_start
        data_offset = local_start_bytes - page_start

        handle = create_fabric_handle(phys_size, device_id)

        temp_va = reserve_va(phys_size, granularity)
        map_handle(temp_va, phys_size, handle)
        set_access(temp_va, phys_size, device_id)

        nbytes = param.numel() * param.element_size()
        check_drv(
            cuda.cuMemcpyDtoD(temp_va + data_offset, param.data_ptr(), nbytes),
            "cuMemcpyDtoD",
        )
        torch.cuda.synchronize()

        unmap_va(temp_va, phys_size)
        free_va(temp_va, phys_size)

        param.untyped_storage().resize_(0)

        handles[(layer_idx, name)] = handle
        sizes[(layer_idx, name)] = phys_size

        logger.debug(
            f"Phase 1: layer={layer_idx}, name={name}, "
            f"phys_size={phys_size}, data_offset={data_offset}"
        )

    torch.cuda.empty_cache()

    return handles, sizes


class DWDPTransport:
    def __init__(self):
        self._handle_set: Optional[MnnvlHandleSet] = None
        self._peer_views: Dict[Tuple[int, int, str], torch.Tensor] = {}
        self._imported_handles: List[int] = []
        self._peer_va_regions: List[Tuple[int, int]] = []
        # Push/ring: writable views into peer buffers (peer's remote region pages)
        # Push: key (target_peer, layer, name) -> list of (tensor, e_start, e_end)
        #       tensor covers MY expert range in target_peer's buffer.
        self._dst_write_views: Dict[Tuple[int, int, str], List[Tuple[torch.Tensor, int, int]]] = {}
        # Ring: key (source_owner, layer, name) -> list of (tensor, e_start, e_end)
        #       tensor covers source_owner's expert range in MY SUCCESSOR's buffer.
        #       Populated only in ring mode.
        self._ring_send_views: Dict[Tuple[int, int, str], List[Tuple[torch.Tensor, int, int]]] = {}
        self._dst_imported_handles: List[int] = []
        self._dst_va_regions: List[Tuple[int, int]] = []
        self._transfer_mode: str = "pull"
        # Retained for the no-spin sender PROCESS (weight_manager_push spawns
        # it with a spec built from these): every rank's per-slot fabric page
        # handle bytes, the pool page size, and MY view's base VA per
        # (peer, slot) so plan pointers can be rebased into the child context.
        self._all_page_handles: Optional[List] = None
        self._dst_page_size: int = 0
        self._dst_slot_vas: Dict[Tuple[int, int], Tuple[int, int]] = {}

    @classmethod
    def create(
        cls,
        layer_weight_specs: LayerWeightSpecs,
        local_params: Dict[Tuple[int, str], torch.Tensor],
        group: dist.ProcessGroup,
        layout: DwdpExpertLayout,
        device_id: int,
        transfer_mode: str = "pull",
    ) -> DWDPTransport:
        transport = cls()
        transport._transfer_mode = transfer_mode
        sorted_keys = sorted(local_params.keys())

        handles, sizes = _copy_local_weights_to_handles(
            sorted_keys, local_params, layer_weight_specs, layout, device_id
        )
        transport._handle_set = MnnvlHandleSet(handles=handles, sizes=sizes)

        transport._import_peer_views(
            sorted_keys, layer_weight_specs, group, layout, device_id
        )

        dist.barrier(group=group.device_group)
        logger.debug(
            f"Transport complete: rank={layout.dwdp_rank}/{layout.dwdp_size}, "
            f"{len(handles)} handles, {len(transport._peer_views)} peer views"
        )
        return transport

    def _import_peer_views(
        self,
        sorted_keys: List[Tuple[int, str]],
        layer_weight_specs: LayerWeightSpecs,
        group: dist.ProcessGroup,
        layout: DwdpExpertLayout,
        device_id: int,
    ) -> None:
        cpu_group = group.cpu_group
        granularity = get_allocation_granularity(device_id)

        handle_list = [self._handle_set.get_handle(li, n) for li, n in sorted_keys]
        fabric_handles, local_posix_fds, use_fabric = export_shareable_handles(
            handle_list, cpu_group, layout.dwdp_rank
        )
        peer_fds: Dict[Tuple[int, int], int] = {}

        key_counts = [None] * layout.dwdp_size
        dist.all_gather_object(key_counts, len(sorted_keys), group=cpu_group)
        if any(count != len(sorted_keys) for count in key_counts):
            raise RuntimeError(
                f"Mismatched DWDP weight handle counts across ranks: {key_counts}"
            )

        if use_fabric:
            all_fabric = [None] * layout.dwdp_size
            dist.all_gather_object(all_fabric, fabric_handles, group=cpu_group)
        else:
            all_fabric = None
            peer_fds = exchange_posix_fds(
                cpu_group,
                layout.dwdp_rank,
                layout.dwdp_size,
                local_posix_fds,
                key_counts,
            )
        logger.info(
            "DWDP handle exchange via %s (%d handles)",
            "FABRIC" if use_fabric else "POSIX fd",
            len(sorted_keys),
        )

        for key_idx, (layer_idx, name) in enumerate(sorted_keys):
            spec = layer_weight_specs[layer_idx][name]

            for peer_rank in range(layout.dwdp_size):
                if peer_rank == layout.dwdp_rank:
                    continue

                fabric_handle = all_fabric[peer_rank][key_idx] if use_fabric else None
                fd = None if use_fabric else peer_fds[(peer_rank, key_idx)]
                peer_handle = import_peer_handle(
                    fabric_handle, fd, use_fabric=use_fabric, peer_rank=peer_rank
                )
                self._imported_handles.append(int(peer_handle))

                peer_start, peer_end = layout.peer_ranges[peer_rank]
                peer_start_bytes = peer_start * spec.expert_bytes
                peer_end_bytes = peer_end * spec.expert_bytes
                peer_page_start = align_down(peer_start_bytes, granularity)
                peer_page_end = align_up(peer_end_bytes, granularity)
                peer_phys_size = peer_page_end - peer_page_start
                peer_data_offset = peer_start_bytes - peer_page_start

                peer_va = reserve_va(peer_phys_size, granularity)
                map_handle(peer_va, peer_phys_size, int(peer_handle))
                set_access(peer_va, peer_phys_size, device_id)
                self._peer_va_regions.append((peer_va, peer_phys_size))

                num_peer_experts = peer_end - peer_start
                peer_tensor = tensor_from_ptr(
                    ptr=peer_va + peer_data_offset,
                    shape=(num_peer_experts,) + spec.full_shape[1:],
                    dtype=spec.dtype,
                    device_id=device_id,
                )
                self._peer_views[(peer_rank, layer_idx, name)] = peer_tensor

        _close_fds(local_posix_fds)
        _close_fds(peer_fds.values())

    @property
    def handle_set(self) -> MnnvlHandleSet:
        assert self._handle_set is not None
        return self._handle_set

    @property
    def peer_views(self) -> Dict[Tuple[int, int, str], torch.Tensor]:
        return self._peer_views

    @property
    def dst_write_views(
        self,
    ) -> Dict[Tuple[int, int, str], List[Tuple[torch.Tensor, int, int]]]:
        """Writable views into peers' composite buffers (push/ring modes).

        Key: (target_peer_rank, layer_idx, weight_name)
        Value: [(writable_tensor_slice, expert_start, expert_end), ...]
        Same format as WeightBuffer.get_remote_slices() but pointing to the
        TARGET peer's buffer (so we can push into it).
        """
        return self._dst_write_views

    @property
    def all_page_handles(self) -> Optional[List]:
        """Per-rank per-slot fabric page handle bytes gathered in
        export_and_import_dst_buffers (push/ring only)."""
        return self._all_page_handles

    @property
    def dst_page_size(self) -> int:
        return self._dst_page_size

    @property
    def dst_slot_vas(self) -> Dict[Tuple[int, int], Tuple[int, int]]:
        """(peer_rank, slot) -> (my base VA of the imported mapping, size)."""
        return self._dst_slot_vas

    @property
    def ring_send_views(
        self,
    ) -> Dict[Tuple[int, int, str], List[Tuple[torch.Tensor, int, int]]]:
        """Writable views into successor's composite buffer (ring mode).

        Key: (source_owner_rank, layer_idx, weight_name)
        Value: [(writable_tensor_slice, expert_start, expert_end), ...]
        The tensor slice covers source_owner's expert range WITHIN successor's
        remote region. Used by ring forwarder: read from own buffer slot,
        write into successor's buffer slot.
        """
        return self._ring_send_views

    def release(self) -> None:
        for va, size in self._peer_va_regions:
            unmap_va(va, size)
            free_va(va, size)
        self._peer_va_regions.clear()

        for h in self._imported_handles:
            release_handle(h)
        self._imported_handles.clear()

        self._peer_views.clear()

        # Release dst-buffer mapped regions (push/ring)
        for va, size in self._dst_va_regions:
            unmap_va(va, size)
            free_va(va, size)
        self._dst_va_regions.clear()

        for h in self._dst_imported_handles:
            release_handle(h)
        self._dst_imported_handles.clear()

        self._dst_write_views.clear()
        self._ring_send_views.clear()

    def export_and_import_dst_buffers(
        self,
        weight_buffer,
        layer_weight_specs: LayerWeightSpecs,
        group: dist.ProcessGroup,
        layout: DwdpExpertLayout,
        device_id: int,
        mode: str = "push",
    ) -> None:
        """Exchange per-page pool handles so peers can WRITE into my composite buffer.

        In shareable mode, the PagePool uses per-page fabric handles (one
        cuMemCreate per page). Each rank exports its page handles + layout
        metadata. Peers import them, map each page at a fresh VA, and construct
        writable tensor views pointing into the target rank's remote-expert
        regions.

        mode="push": import EVERY peer's pages; build views covering only MY
        expert range in each peer's buffer -> self._dst_write_views keyed by
        (target_peer_rank, layer_idx, weight_name).

        mode="ring": import ONLY the ring successor's pages; build views covering
        EVERY owner's expert range present in the successor's remote region (I
        store-and-forward all of them) -> self._ring_send_views keyed by
        (source_owner_rank, layer_idx, weight_name).

        Both dicts use the same slice format as WeightBuffer.get_remote_slices().
        """
        cpu_group = group.cpu_group
        rank = layout.dwdp_rank
        granularity = get_allocation_granularity(device_id)
        page_pool = weight_buffer._page_pool

        if page_pool is None or not page_pool.shareable:
            raise RuntimeError(
                "export_and_import_dst_buffers requires a shareable PagePool "
                "(pass shareable=True to WeightBuffer.create)"
            )

        page_size = page_pool.page_size

        # Export my per-page fabric handles for each slot. Batch ALL pages into a
        # single export_shareable_handles call: it runs one all-reduce collective
        # (all_ranks_ok) regardless of list length, so a single call keeps the
        # collective count symmetric across ranks even when slot page counts
        # differ (pre/post regions round up to a page independently per rank).
        num_slots = page_pool.num_slots
        slot_page_counts = [page_pool.num_pages(slot) for slot in range(num_slots)]
        flat_handles = [
            page_pool.page_handle(slot, pi)
            for slot in range(num_slots)
            for pi in range(slot_page_counts[slot])
        ]
        flat_fb, _, use_fabric = export_shareable_handles(flat_handles, cpu_group, rank)
        if not use_fabric:
            # dst-buffer views are shared via all_gather_object of opaque handle
            # bytes; POSIX fds are process-local ints and cannot round-trip that
            # way (they need the SCM_RIGHTS socket dance). push/ring therefore
            # require FABRIC. pull mode is unaffected (it never calls this).
            raise RuntimeError(
                "DWDP push/ring modes require FABRIC-shareable handles, but this "
                "platform fell back to POSIX fd export. Use --dwdp-transfer-mode "
                "pull, or enable fabric (IMEX channel) for push/ring."
            )
        my_page_handles_bytes = []
        cursor = 0
        for slot in range(num_slots):
            n = slot_page_counts[slot]
            my_page_handles_bytes.append(list(flat_fb[cursor : cursor + n]))
            cursor += n

        # Export layout info: per (layer, name) -> byte offsets within the slot
        # where each remote slice begins + shape/dtype metadata.
        my_layout_info = {}
        for layer_idx in weight_buffer.layer_indices:
            buf_slot = weight_buffer.buffer_index_for_layer(layer_idx)
            for name in weight_buffer.weight_names(layer_idx):
                spec = layer_weight_specs[layer_idx][name]
                pool_bytes = weight_buffer.get_remote_slice_pool_bytes(layer_idx, name)
                remote_slices = weight_buffer.get_remote_slices(layer_idx, name)
                slices_info = []
                for (_, e_start, e_end), pb in zip(remote_slices, pool_bytes):
                    slices_info.append((pb, e_start, e_end))
                my_layout_info[(layer_idx, name)] = {
                    "slot": buf_slot,
                    "slices": slices_info,
                    "shape_tail": tuple(spec.full_shape[1:]),
                    "dtype": str(spec.dtype),
                }

        # All-gather
        all_page_handles = [None] * layout.dwdp_size
        dist.all_gather_object(all_page_handles, my_page_handles_bytes, group=cpu_group)
        self._all_page_handles = all_page_handles
        self._dst_page_size = page_size

        all_layout = [None] * layout.dwdp_size
        dist.all_gather_object(all_layout, my_layout_info, group=cpu_group)

        if mode == "ring":
            succ = (rank + 1) % layout.dwdp_size
            owner_ranges = [
                (owner, layout.peer_ranges[owner])
                for owner in range(layout.dwdp_size)
            ]
            self._import_peer_pages(
                peer_rank=succ,
                peer_page_handles=all_page_handles[succ],
                peer_layout_info=all_layout[succ],
                device_id=device_id,
                granularity=granularity,
                page_size=page_size,
                owner_ranges=owner_ranges,
                target=self._ring_send_views,
                key_by_owner=True,
            )
            n_views = len(self._ring_send_views)
            what = f"ring send views into succ={succ}"
        else:
            owner_ranges = [(rank, layout.peer_ranges[rank])]
            for peer_rank in range(layout.dwdp_size):
                if peer_rank == rank:
                    continue
                self._import_peer_pages(
                    peer_rank=peer_rank,
                    peer_page_handles=all_page_handles[peer_rank],
                    peer_layout_info=all_layout[peer_rank],
                    device_id=device_id,
                    granularity=granularity,
                    page_size=page_size,
                    owner_ranges=owner_ranges,
                    target=self._dst_write_views,
                    key_by_owner=False,
                )
            n_views = len(self._dst_write_views)
            what = "writable views into peers"

        dist.barrier(group=group.device_group)
        logger.info(
            f"DWDP dst-buffer exchange ({mode}): rank={rank}/{layout.dwdp_size}, "
            f"{n_views} {what}"
        )

    def _import_peer_pages(
        self,
        peer_rank: int,
        peer_page_handles: List[List],
        peer_layout_info: Dict,
        device_id: int,
        granularity: int,
        page_size: int,
        owner_ranges: List[Tuple[int, Tuple[int, int]]],
        target: Dict[Tuple[int, int, str], List[Tuple[torch.Tensor, int, int]]],
        key_by_owner: bool,
    ) -> None:
        """Import one peer's per-page fabric handles and build writable tensor views.

        Each slot's pages are imported and mapped into a contiguous VA block.
        Then, for each (layer, name), use the layout metadata to find where
        target expert ranges fall and create writable tensor views.
        """
        # Import and map each slot's pages into contiguous VA
        imported_slot_vas = []  # [(va_base, total_size), ...]
        for slot in range(len(peer_page_handles)):
            page_handle_bytes_list = peer_page_handles[slot]
            num_pages = len(page_handle_bytes_list)
            if num_pages == 0:
                imported_slot_vas.append((0, 0))
                continue

            total_size = num_pages * page_size
            va = reserve_va(total_size, granularity)
            self._dst_va_regions.append((va, total_size))
            self._dst_slot_vas[(peer_rank, slot)] = (va, total_size)

            for pi, fb in enumerate(page_handle_bytes_list):
                if fb is None:
                    continue
                peer_handle = import_peer_handle(
                    fb, None, use_fabric=True, peer_rank=peer_rank
                )
                self._dst_imported_handles.append(int(peer_handle))
                page_va = va + pi * page_size
                map_handle(page_va, page_size, int(peer_handle), offset=0)

            set_access(va, total_size, device_id)
            imported_slot_vas.append((va, total_size))

        # Build writable tensor views for each (layer, name)
        for (layer_idx, name), info in peer_layout_info.items():
            slot = info["slot"]
            va_base, _ = imported_slot_vas[slot]
            if va_base == 0:
                continue

            shape_tail = info["shape_tail"]
            dtype_str = info["dtype"]
            dtype = getattr(torch, dtype_str.replace("torch.", ""))

            expert_bytes = 1
            for d in shape_tail:
                expert_bytes *= d
            expert_bytes *= torch.tensor([], dtype=dtype).element_size()

            for owner_rank, (own_start, own_end) in owner_ranges:
                for pool_byte_offset, e_start, e_end in info["slices"]:
                    overlap_start = max(own_start, e_start)
                    overlap_end = min(own_end, e_end)
                    if overlap_start >= overlap_end:
                        continue

                    intra_slice_offset = (overlap_start - e_start) * expert_bytes
                    ptr = va_base + pool_byte_offset + intra_slice_offset
                    num_experts = overlap_end - overlap_start

                    writable_tensor = tensor_from_ptr(
                        ptr=ptr,
                        shape=(num_experts,) + shape_tail,
                        dtype=dtype,
                        device_id=device_id,
                    )

                    key_head = owner_rank if key_by_owner else peer_rank
                    key = (key_head, layer_idx, name)
                    target.setdefault(key, []).append(
                        (writable_tensor, overlap_start, overlap_end)
                    )
