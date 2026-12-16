"""Exercise the real vLLM CUDA IPC transport, without loading a checkpoint.

    torchrun --standalone --nproc-per-node=8 OEPLB/vllm_a800/ipc_smoke.py

Tests ordering, peer transfers and collective agreement, not overlap speed.
"""
from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from OEPLB.src.async_swapper import _IpcMigration
from OEPLB.src.rebalancer import SwapOp

WORLD = 8
LOCAL = 16
TIMEOUT = timedelta(seconds=180)


def _plan(mapping, pairs):
    after = list(mapping)
    swaps = []
    for a, b in pairs:
        swaps.append(SwapOp(0, a, b, a // LOCAL, b // LOCAL, after[a], after[b], 0.0))
        after[a], after[b] = after[b], after[a]
    return swaps, after


def _weights(mapping, rank, device):
    # Every element is an exactly representable BF16 integer. A second,
    # non-contiguous projection exercises the sender-side packing path.
    start = rank * LOCAL
    ids = torch.tensor(mapping[start:start + LOCAL], device=device).view(-1, 1, 1)
    pos = torch.arange(257 * 129, device=device).view(1, 257, 129)
    gate = ((ids * 31 + pos) % 251).to(torch.bfloat16)
    down = ((ids * 17 + 2 * pos) % 251).to(torch.bfloat16).transpose(1, 2)
    return [gate, down]


@torch.inference_mode()
def _run(group, rank, device):
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    def transport(cap):
        return _IpcMigration(rank, LOCAL, cap, cpu_group=group, runtime_factory=CudaRTLibrary)

    ipc = transport(8 * 1024**2)
    original = list(range(WORLD * LOCAL))
    live = _weights(original, rank, device)
    addresses = [x.data_ptr() for x in live]
    weights = [live]

    def verify(local_ok, check):
        results = ipc.gather(bool(local_ok))
        failed = [r for r, ok in enumerate(results) if not ok]
        if failed:
            raise RuntimeError(f"{check} failed on ranks {failed}")

    def check_contents(mapping):
        expected = _weights(mapping, rank, device)
        ok = all(torch.equal(x, y) for x, y in zip(live, expected))
        verify(ok and [t.data_ptr() for t in live] == addresses, "resident BF16 weights")

    # A repeated slot forms a three-cycle. Five ranks must take part in
    # synchronization without allocating or opening any transfer buffers.
    three = [(0, 16), (16, 32)]
    # Test all directed GPU pairs, one distinct local slot per peer.
    mesh = [(a * LOCAL + b, b * LOCAL + a)
            for a in range(WORLD) for b in range(a + 1, WORLD)]
    for pairs in (three, mesh):
        mapping = original
        for edges in (pairs, list(reversed(pairs))):
            plan, target = _plan(mapping, edges)
            pending = ipc.stage(plan, weights)
            verify(pending is not None, "staging")
            involved = any(rank in (s.rank_a, s.rank_b) for s in plan)
            local_ok = bool(pending.sends) == bool(pending.receives) == involved
            local_ok &= (pending.pointer is not None) == involved
            # Read the old layout while the migration stream is active.
            before_install = [t.clone() for t in live]
            workers = torch.ones((), device=device)
            dist.all_reduce(workers)
            installed = ipc.install(pending)
            expected = _weights(mapping, rank, device)
            verify(local_ok and installed == plan and workers.item() == WORLD
                   and all(torch.equal(x, y) for x, y in zip(before_install, expected)),
                   "old layout visible until commit")
            check_contents(target)
            mapping = target
        verify(mapping == original, "inverse permutation")

    plan, _ = _plan(original, three)
    pending = ipc.stage(plan, weights)
    verify(pending is not None, "staging for shutdown")
    verify(ipc.install(pending, discard=True) is None, "discard staged weights")
    check_contents(original)
    limited = transport(256)
    verify(limited.stage(plan, weights) is None, "collective staging limit")
    check_contents(original)
    # Reject inconsistent plans on every rank before allocation or writes.
    rejected = False
    try:
        ipc.stage(plan if rank != 0 else plan[::-1], weights)
    except ValueError as exc:
        rejected = "disagree" in str(exc)
    verify(rejected, "plan disagreement")
    check_contents(original)
    if rank == 0:
        print("AERO_IPC_SMOKE_PASS", json.dumps({
            "world": WORLD, "slots_per_gpu": LOCAL, "dtype": "bfloat16",
            "three_cycle_idle_ranks": 5, "peer_pairs": len(mesh),
            "inverse": True, "old_layout": True, "cap_skip": True, "discard": True,
            "mismatched_plan_rejected": True,
        }), flush=True)


def main():
    rank = int(os.environ.get("RANK", "-1"))
    local = int(os.environ.get("LOCAL_RANK", "-1"))
    if (int(os.environ.get("WORLD_SIZE", "0")) != WORLD
            or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != WORLD
            or not 0 <= rank == local < WORLD):
        raise RuntimeError("Use torchrun --standalone --nproc-per-node=8 on one node")
    if not torch.version.cuda or torch.cuda.device_count() != WORLD:
        raise RuntimeError("Expected eight visible NVIDIA GPUs with CUDA PyTorch")
    torch.cuda.set_device(local)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA support is required")
    dist.init_process_group("nccl", timeout=TIMEOUT)
    try:
        group = dist.new_group(backend="gloo", timeout=TIMEOUT)
        _run(group, rank, torch.device("cuda", local))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
