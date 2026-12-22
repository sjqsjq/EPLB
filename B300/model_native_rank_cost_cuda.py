"""Measure actual eight-rank DeepEP reduction cost on synthetic V3-shaped inputs."""
import argparse
import json
import os
import time
from pathlib import Path

import deep_ep
import torch
import torch.distributed as dist
from sglang.srt.layers.moe.canonical_moe_reduce import SlotContributions
from sglang.srt.layers.moe.native_rank_reduce import combine_native_rank


def benchmark(buffer, rank, world, n, hidden=7168, topk=8, slots=32):
    rows = torch.arange(n, device='cuda')
    columns = torch.arange(hidden, device='cuda')
    x = torch.sin((rows[:, None] * hidden + columns) / 31 + rank / 13).to(torch.bfloat16)
    logical = ((rows[:, None] + rank * 7) % slots +
               torch.arange(topk, device='cuda')[None, :] * slots).contiguous()
    weights = torch.softmax(torch.cos(torch.arange(n * topk, device='cuda', dtype=torch.float32).reshape(n, topk) / 7), dim=1)
    dc = deep_ep.Buffer.get_dispatch_config(world)
    cc = deep_ep.Buffer.get_combine_config(world)
    per_rank, per_rdma, per_expert, in_rank, event = buffer.get_dispatch_layout(logical, world * slots)
    received, ids, local_weights, _, handle, event = buffer.dispatch(
        x, topk_idx=logical, topk_weights=weights, num_tokens_per_rank=per_rank,
        num_tokens_per_rdma_rank=per_rdma, num_tokens_per_expert=per_expert,
        is_token_in_rank=in_rank, config=dc)
    torch.cuda.synchronize()
    selected = ids.clamp_min(0) + slots * rank
    experts = (received[:, None, :].float() + selected[:, :, None] / 32).to(torch.bfloat16).reshape(-1, hidden).contiguous()
    index = torch.arange(ids.numel(), device='cuda', dtype=torch.int32).reshape(ids.shape)
    contributions = SlotContributions(experts, ids, index, local_weights)

    def reduce(direct):
        return combine_native_rank(buffer, handle, contributions, weights, logical, rank, world,
                                   slots, cc, True, dist.group.WORLD, False, direct=direct)[0]

    # Independently compare every element before starting the timed measurements.
    direct = reduce(True).clone()
    reconstructed = reduce(False).clone()
    torch.cuda.synchronize()
    differing = int((direct != reconstructed).sum())
    for _ in range(2):
        reduce(True)
        reduce(False)
    measurements = []
    for iteration in range(5):
        for mode in ('direct', 'reconstruction') if iteration % 2 == 0 else ('reconstruction', 'direct'):
            dist.barrier()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            host = time.perf_counter()
            start.record()
            result = reduce(mode == 'direct')
            stop.record()
            torch.cuda.synchronize()
            measurements.append(dict(mode=mode, iteration=iteration, gpu_ms=start.elapsed_time(stop),
                                     host_ms=(time.perf_counter() - host) * 1000))
    return dict(rank=rank, source_rows=n, hidden=hidden, topk=topk, received_rows=received.shape[0],
                equal_elements=direct.numel()-differing, differing_elements=differing, measurements=measurements)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    device = int(os.environ['LOCAL_RANK'])
    if world != 8:
        raise ValueError('Expected eight ranks')
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=torch.device('cuda', device))
    buffer = deep_ep.Buffer(dist.group.WORLD, 1024 * 1024**2, 0, explicitly_destroy=True)
    try:
        for n in (128, 512):
            local = benchmark(buffer, rank, world, n)
            results = [None] * world
            dist.all_gather_object(results, local)
            if rank == 0:
                args.out.mkdir(parents=True, exist_ok=True)
                (args.out / f'rows-{n}.json').write_text(json.dumps(results, indent=2) + '\n')
                print(f'rows={n} rank-count={world}, mismatches={sum(r["differing_elements"] for r in results)}', flush=True)
            dist.barrier()
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
