"""Integration test for the DWDP no-spin push path (nslots=1 + runway).

Drives the PRODUCTION `PushCounterSet` and `NospinLanes`
(sglang.srt.layers.moe.dwdp) through a multi-generation pipeline across
4 GPUs / 4 processes. Pushes are pre-enqueued from the main thread onto
per-peer lane streams (hook model: prime runway, then advance(g + runway)
after each consume) and are gated entirely on the device:

  * symmetric correctness (default): every rank is both receiver and
    sender. Each sender stamps its disjoint block in the receiver's ring
    slot with a per-generation value; the receiver validates every stamp of
    every generation BEFORE publishing consumption. Covers ring reuse,
    WAR across the runway, and the pass-wrap gap (fake L=5, depth=3 gives
    WAR gaps [2, 2, 5, 3, 3]).
  * asymmetric no-hang (--asym): ranks 1..3 stop consuming after
    --gens-small, pre-enqueue the rest of their pushes, then BLOCK their
    host thread at a barrier; rank0 keeps consuming --gens generations.
    PASS iff rank0 completes: proves the enqueued lanes self-resolve on
    the device with every other host thread blocked (the failure mode of
    the host sender-thread design), and that a stalled receiver parks only
    its own lane (the failure mode of the single-egress inline variant).
  * bandwidth (--bw): skips per-gen validation and reports per-rank ingest
    GB/s (only meaningful on an idle machine).

Run from the repo root:
  PYTHONPATH=python python3 test_push_nospin_integration.py
  PYTHONPATH=python python3 test_push_nospin_integration.py --asym
  PYTHONPATH=python python3 test_push_nospin_integration.py --bw \
      --block-mib 64 --gens 200
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import driver as cuda

NPROCS = 4


class _GroupShim:
    """PushCounterSet expects the sglang GroupCoordinator interface (only
    .cpu_group is used for the handle all-gather)."""

    def __init__(self, cpu_group):
        self.cpu_group = cpu_group


def _worker(rank, args, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=NPROCS)
    torch.cuda.set_device(rank)
    torch.cuda.init()

    from sglang.srt.distributed.device_communicators.vmm_utils import (
        export_shareable_handles,
        import_peer_handle,
    )
    from sglang.srt.layers.moe.dwdp.ipc_events import PushCounterSet, _check
    from sglang.srt.layers.moe.dwdp.vmm import (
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
    from sglang.srt.layers.moe.dwdp.weight_manager_push import (
        NospinLanes,
        _compute_war_gaps,
    )

    N = NPROCS
    NM1 = N - 1
    L = args.fake_layers
    depth = args.runway + 1
    B = args.block_mib * 1024 * 1024 if args.block_mib >= 1 else args.block_kib * 1024
    gens = args.gens

    def log(msg):
        print(f"[rank{rank}] {msg}", flush=True)

    # --- my receiver ring: depth slots x NM1 sender blocks x B bytes ---
    gran = get_allocation_granularity(rank)
    ring_bytes = align_up(depth * NM1 * B, gran)
    ring_handle = create_fabric_handle(ring_bytes, rank)
    ring_va = reserve_va(ring_bytes, gran)
    map_handle(ring_va, ring_bytes, ring_handle)
    set_access(ring_va, ring_bytes, rank)
    _check(cuda.cuMemsetD8(ring_va, 0, ring_bytes), "ring memset")
    _check(cuda.cuCtxSynchronize(), "ring memset sync")

    fabric_handles, _fds, use_fabric = export_shareable_handles(
        [ring_handle], dist.group.WORLD, rank
    )
    if not use_fabric:
        log("SKIP: fabric handles unsupported on this platform")
        dist.destroy_process_group()
        sys.exit(2)
    all_handles = [None] * N
    dist.all_gather_object(all_handles, fabric_handles[0])

    peer_ring_base = {}
    imported = []
    peer_vas = []
    for peer in range(N):
        if peer == rank:
            continue
        h = import_peer_handle(all_handles[peer], None, use_fabric=True, peer_rank=peer)
        imported.append(int(h))
        va = reserve_va(ring_bytes, gran)
        map_handle(va, ring_bytes, int(h))
        set_access(va, ring_bytes, rank)
        peer_vas.append((va, ring_bytes))
        peer_ring_base[peer] = va

    # torch view over my own ring for validation: [depth, NM1, B/4] int32
    own_ring = tensor_from_ptr(
        ptr=ring_va, shape=(depth, NM1, B // 4), dtype=torch.int32, device_id=rank
    )

    # --- production counters ---
    counters = PushCounterSet(
        dwdp_rank=rank,
        dwdp_size=N,
        device_id=rank,
        group=_GroupShim(dist.group.WORLD),
    )

    # --- sender payload: stamp my block in the peer's ring slot ---
    # One src buffer PER PEER: lanes run concurrently, a shared buffer would
    # race between one lane's memset and another lane's copy.
    srcs = {
        p: torch.empty(B // 4, dtype=torch.int32, device=f"cuda:{rank}")
        for p in range(N)
        if p != rank
    }

    def sender_idx(sender: int, receiver: int) -> int:
        return sender - (1 if sender > receiver else 0)

    def stamp_value(gen: int, sender: int) -> int:
        return (gen * 1000 + sender) & 0x7FFFFFFF

    def enqueue_payload(peer: int, gen: int, stream: torch.cuda.Stream) -> None:
        sh = int(stream.cuda_stream)
        slot = ((gen - 1) % L) % depth
        val = stamp_value(gen, rank)
        src_ptr = srcs[peer].data_ptr()
        _check(
            cuda.cuMemsetD32Async(src_ptr, val, B // 4, sh),
            "stamp memset",
        )
        dst = peer_ring_base[peer] + (slot * NM1 + sender_idx(rank, peer)) * B
        _check(
            cuda.cuMemcpyDtoDAsync(dst, src_ptr, B, sh),
            "stamp copy",
        )

    lanes = NospinLanes(
        counters=counters,
        dwdp_rank=rank,
        dwdp_size=N,
        depth=depth,
        num_steps=L,
        enqueue_payload=enqueue_payload,
        device_id=rank,
    )

    gaps = _compute_war_gaps(L, depth)
    if rank == 0:
        log(f"config: L={L} depth={depth} gaps={gaps} block={B}B gens={gens}")

    dist.barrier()
    lanes.advance(args.runway)  # prime the runway (prefetch_first_layers)

    # --- receiver loop ---
    my_gens = gens if (not args.asym or rank == 0) else args.gens_small
    compute_stream = torch.cuda.current_stream()
    errors = []
    t0 = time.time()
    for g in range(1, my_gens + 1):
        counters.wait_all_landed(g, compute_stream)
        if not args.bw:
            slot = ((g - 1) % L) % depth
            for s in range(N):
                if s == rank:
                    continue
                blk = own_ring[slot, sender_idx(s, rank)]
                mn = int(blk.min().item())
                mx = int(blk.max().item())
                exp = stamp_value(g, s)
                if mn != exp or mx != exp:
                    errors.append(
                        f"gen={g} slot={slot} sender={s}: "
                        f"min={mn} max={mx} expected={exp}"
                    )
        counters.publish_consume(g, compute_stream)
        lanes.advance(g + args.runway)  # hook: top up the lanes
        if args.compute_ms > 0:
            compute_stream.synchronize()
            time.sleep(args.compute_ms / 1000.0)
    if args.asym and rank != 0:
        # Run-ahead: pre-enqueue every remaining push, then block this host
        # thread at the barrier. rank0 must still receive all generations
        # purely via device-side gate resolution.
        lanes.advance(gens + args.runway)
    # NOT torch.cuda.synchronize(): lanes toward stalled receivers are
    # legitimately parked on device gates; only the consume loop must be done.
    compute_stream.synchronize()
    elapsed = time.time() - t0

    if args.bw:
        gb = my_gens * NM1 * B / 1e9
        log(f"BW: {my_gens} gens, ingest {gb:.2f} GB in {elapsed:.3f}s "
            f"= {gb / elapsed:.1f} GB/s")

    log(f"receive loop done ({my_gens} gens, {elapsed:.2f}s), waiting peers...")
    dist.barrier()  # asym: idle hosts sit blocked here while rank0 consumes
    # Drain before teardown: jump every cons word to `gens` so all enqueued
    # generations (<= gens + runway; min WAR gap = runway) pass their gates,
    # then wait for the whole device to go idle before unmapping IPC memory.
    counters.publish_consume(gens, compute_stream)
    torch.cuda.synchronize()
    dist.barrier()

    # --- results ---
    n_err = torch.tensor([len(errors)], dtype=torch.int64)
    dist.all_reduce(n_err)
    for e in errors[:10]:
        log(f"ERROR: {e}")
    if rank == 0:
        mode = "asym" if args.asym else ("bw" if args.bw else "sym")
        if int(n_err.item()) == 0:
            log(f"RESULT[{mode}]: PASS (correctness OK, no deadlock)")
        else:
            log(f"RESULT[{mode}]: FAIL ({int(n_err.item())} stamp errors)")

    # --- cleanup ---
    counters.release()
    for va, sz in peer_vas:
        unmap_va(va, sz)
        free_va(va, sz)
    for h in imported:
        release_handle(h)
    unmap_va(ring_va, ring_bytes)
    free_va(ring_va, ring_bytes)
    release_handle(ring_handle)
    dist.barrier()
    dist.destroy_process_group()
    if len(errors) > 0:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake-layers", type=int, default=5,
                    help="fake MoE steps per pass (L)")
    ap.add_argument("--runway", type=int, default=2, help="depth = runway+1")
    ap.add_argument("--block-kib", type=int, default=1024,
                    help="per-sender block KiB (used when --block-mib 0)")
    ap.add_argument("--block-mib", type=int, default=0,
                    help="per-sender block MiB (overrides --block-kib)")
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--gens-small", type=int, default=8,
                    help="gens for ranks 1..3 in --asym mode")
    ap.add_argument("--compute-ms", type=float, default=0.0,
                    help="fake per-gen compute (ms)")
    ap.add_argument("--asym", action="store_true",
                    help="asymmetric tail scenario (deadlock regression)")
    ap.add_argument("--bw", action="store_true",
                    help="bandwidth mode (skip validation)")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    port = 29000 + (os.getpid() % 1000)
    ctx = mp.spawn(_worker, args=(args, port), nprocs=NPROCS, join=False)
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        if ctx.join(timeout=5):
            print("ALL PROCS EXITED CLEANLY", flush=True)
            return
    print(f"TIMEOUT after {args.timeout}s -> HANG / FAIL", flush=True)
    for p in ctx.processes:
        if p.is_alive():
            p.terminate()
    sys.exit(3)


if __name__ == "__main__":
    main()
