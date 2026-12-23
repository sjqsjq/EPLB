"""Eight-rank exact sparse restore using an original DeepEP combine handle.

The reuse timing excludes construction of that handle. The rebuild timing includes
actual original-layout dispatch of a small dummy feature tensor every iteration.
This remains a synthetic reduction-path experiment, without serving integration.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import deep_ep
import torch
import torch.distributed as dist
from sglang.srt.layers.moe.canonical_moe_reduce import SlotContributions
from sglang.srt.layers.moe.native_rank_reduce import bare_combine, combine_native_rank, native_partial

from model_sparse_rank_reduce_cuda import restore_original_slots


def native_handle_reduce(buffer, original, physical, contributions, mapping, rank, world, slots,
                         rows_per_source, topk, combine_config, validate=True):
    keys, values, weights, moved, routed = restore_original_slots(
        physical, contributions, mapping, rank, world, slots, validate=validate, fused=True)
    prefix, _, _, source_indices, _, _ = original
    n = source_indices.numel()
    boundaries = prefix[:, rank].contiguous()
    source_ranks = torch.bucketize(torch.arange(n, device='cuda', dtype=boundaries.dtype),
                                   boundaries, right=True).long()
    if rows_per_source is None:
        origin_keys = (source_ranks << 32) | source_indices.long()
        ordered, order = origin_keys.sort()
        keys_encoded = (keys[:, 0] << 32) | keys[:, 1]
        positions = torch.searchsorted(ordered, keys_encoded)
        if validate and keys_encoded.numel() and (bool((positions >= n).any())
                                                   or not torch.equal(ordered[positions], keys_encoded)):
            raise ValueError('Original handle variable receive groups mismatch')
        group = order[positions]
    else:
        origin_keys = source_ranks * rows_per_source + source_indices.long()
        lookup = torch.full((world * rows_per_source,), -1, dtype=torch.long, device='cuda')
        lookup[origin_keys] = torch.arange(n, device='cuda')
        group = lookup[keys[:, 0] * rows_per_source + keys[:, 1]]
    if validate and (int(boundaries[-1]) != n or origin_keys.unique().numel() != n
                     or int((group < 0).sum()) != 0):
        raise ValueError('Original handle does not match actual restored source groups')
    ids = torch.full((n, topk), -1, dtype=torch.int64, device='cuda')
    index = torch.zeros((n, topk), dtype=torch.int32, device='cuda')
    group_weights = torch.zeros((n, topk), dtype=weights.dtype, device='cuda')
    key_slots = keys[:, 2]
    ids[group, key_slots] = 0
    index[group, key_slots] = torch.arange(len(keys), device='cuda', dtype=torch.int32)
    group_weights[group, key_slots] = weights
    if validate and int((ids >= 0).sum()) != len(keys):
        raise ValueError('Restored source slots are not unique')
    partial = native_partial(values.contiguous(), ids, group_weights, index)
    result, _ = bare_combine(buffer, original, partial, combine_config, True)
    return result, moved, routed


def case(buffer, rank, world, n, scenario, permutation, uneven=False, optimized=False, single_source=False, counts=False):
    hidden, slots, topk = 7168, 32, 8
    local_n = (0, 1, n, n//2, 0, n*2, n*3//4, n//4)[rank] if uneven else n
    if single_source:
        local_n=n if rank==0 else 0
    rows = torch.arange(local_n, device='cuda')
    columns = torch.arange(hidden, device='cuda')
    x = torch.sin((rows[:, None] * hidden + columns) / 31 + rank / 13).to(torch.bfloat16)
    logical = (rows[:, None] * 13 + rank * 3 + torch.arange(topk, device='cuda')[None, :] * 7) % (world * slots)
    if single_source:
        # Concentrate on the first logical owner so other ranks have zero received rows.
        logical = (rows[:, None] * 13 + torch.arange(topk, device='cuda')[None, :] * 3) % slots
    logical = logical.contiguous()
    weights = torch.softmax(torch.cos(torch.arange(local_n * topk, device='cuda', dtype=torch.float32).reshape(local_n, topk) / 7), dim=1)
    if not local_n:
        logical = logical.new_empty(logical.shape)
        weights = weights.new_empty(weights.shape)
    dummy = torch.zeros((local_n, 128), device='cuda', dtype=torch.bfloat16)
    dc, cc = deep_ep.Buffer.get_dispatch_config(world), deep_ep.Buffer.get_combine_config(world)

    def dispatch(payload, ids):
        per_rank, per_rdma, per_expert, in_rank, _ = buffer.get_dispatch_layout(ids, world * slots)
        return buffer.dispatch(payload, topk_idx=ids, topk_weights=weights,
                               num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
                               num_tokens_per_expert=per_expert, is_token_in_rank=in_rank,
                               expert_alignment=128 if optimized else 1, config=dc)

    def expert_dispatch(mapping):
        received, ids, local_weights, _, handle, _ = dispatch(x, mapping[logical])
        torch.cuda.synchronize()
        selected = mapping.argsort()[(ids.clamp_min(0) + rank * slots).long()]
        values = (received[:, None, :].float() + selected[:, :, None] / 32).to(torch.bfloat16)
        values = values.reshape(-1, hidden).contiguous()
        index = torch.arange(ids.numel(), device='cuda', dtype=torch.int32).reshape(ids.shape)
        return handle, SlotContributions(values, ids, index, local_weights)

    identity = torch.arange(world * slots, device='cuda')
    original, original_experts = expert_dispatch(identity)
    native, _ = combine_native_rank(buffer, original, original_experts, weights, logical, rank, world, slots,
                                    cc, True, dist.group.WORLD, False, direct=True)
    native = native.clone()
    physical, experts = expert_dispatch(permutation)
    def reduce(mode, validate=False):
        if mode == 'full':
            result = combine_native_rank(buffer, physical, experts, weights, logical, rank, world, slots,
                                         cc, True, dist.group.WORLD, False, direct=False)[0]
            return result, None, None
        if mode in ('optimized_handle','optimized_counts'):
            from sparse_native_reduce import combine_sparse_original
            result, _, moved, routed = combine_sparse_original(buffer, physical, experts, weights, logical, permutation.argsort(),
                                                                rank, world, slots, dc, cc, True, validate,
                                                                count_optimized=mode=='optimized_counts')
            return result, moved, routed
        handle = original
        if mode == 'rebuilt_handle':
            _, _, _, _, handle, _ = dispatch(dummy, logical)
        return native_handle_reduce(buffer, handle, physical, experts, permutation.argsort(), rank, world,
                                    slots, None if uneven or single_source else n, topk, cc, validate)

    modes = ('full', 'reused_handle', 'rebuilt_handle', 'optimized_handle') if optimized else ('full', 'reused_handle', 'rebuilt_handle')
    if counts:
        modes+=('optimized_counts',)
    report = dict(rank=rank, scenario=scenario, rows=n, hidden=hidden, output_elements=local_n*hidden)
    if optimized:
        report.update(source_rows_pattern='single_source' if single_source else 'uneven' if uneven else 'uniform', actual_source_rows=local_n)
    for mode in modes:
        result, moved, routed = reduce(mode, validate=True)
        torch.cuda.synchronize()
        report[f'{mode}_native_mismatches'] = int((result != native).sum())
        if moved is not None:
            report.update(moved_slots=moved, routed_slots=routed)
    mismatch = torch.tensor(sum(report[f'{mode}_native_mismatches'] for mode in modes), device='cuda')
    dist.all_reduce(mismatch)
    if int(mismatch):
        return report
    for _ in range(2):
        for mode in modes:
            reduce(mode)
    report['measurements'] = []
    for i in range(5):
        order = modes[i % len(modes):] + modes[:i % len(modes)]
        for mode in order:
            dist.barrier()
            torch.cuda.synchronize()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            host = time.perf_counter()
            start.record()
            result, _, _ = reduce(mode)
            stop.record()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - host) * 1000
            report['measurements'].append(dict(iteration=i, mode=mode, gpu_ms=start.elapsed_time(stop),
                                              host_ms=elapsed, mismatches=int((result != native).sum())))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--optimized', action='store_true')
    parser.add_argument('--single-source', action='store_true', help='Extreme idle source and destination ranks')
    parser.add_argument('--counts', action='store_true', help='Compare count exchange without the extra sum collective')
    args = parser.parse_args()
    if args.single_source and not args.optimized:
        parser.error('--single-source requires --optimized')
    if args.counts and not args.optimized:
        parser.error('--counts requires --optimized')
    rank, world, device = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    if world != 8:
        raise ValueError('Expected exactly eight ranks')
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=torch.device('cuda', device))
    buffer = deep_ep.Buffer(dist.group.WORLD, 512*1024**2, 0, explicitly_destroy=True)
    try:
        identity = torch.arange(world * 32, device='cuda')
        sparse = identity.clone()
        sparse[0], sparse[32] = identity[32], identity[0]
        sparse[7], sparse[99] = identity[99], identity[7]
        dense = identity.flip(0)
        exact = True
        patterns = (False,) if args.single_source else (False, True) if args.optimized else (False,)
        modes = ('full', 'reused_handle', 'rebuilt_handle', 'optimized_handle') if args.optimized else ('full', 'reused_handle', 'rebuilt_handle')
        if args.counts:
            modes+=('optimized_counts',)
        scenarios=(('sparse',sparse),('dense',dense))
        if args.single_source and args.counts:
            unused=identity.clone()
            unused[200],unused[232]=identity[232],identity[200]
            scenarios+=(('no_moved_route',unused),)
        for uneven in patterns:
            for n in ((1, 8, 1024) if args.single_source else (128, 512)):
                for scenario, perm in scenarios:
                    local = case(buffer, rank, world, n, scenario, perm, uneven, args.optimized, args.single_source,args.counts)
                    reports = [None]*world
                    dist.all_gather_object(reports, local)
                    if rank == 0:
                        args.out.mkdir(parents=True, exist_ok=True)
                        pattern='single-source' if args.single_source else 'uneven' if uneven else 'uniform'
                        label = f'{pattern}-{scenario}-{n}' if args.optimized else f'{scenario}-{n}'
                        (args.out / f'{label}.json').write_text(json.dumps(reports, indent=2) + '\n')
                        print(label, {f'{mode}_native_mismatches': sum(r[f'{mode}_native_mismatches'] for r in reports)
                                      for mode in modes}, flush=True)
                    exact = exact and all(not r[f'{mode}_native_mismatches'] for r in reports for mode in modes)
                    exact = exact and all(not sample['mismatches'] for r in reports for sample in r.get('measurements', []))
                    dist.barrier()
        if not exact:
            raise ValueError('Native handle reconstruction differs from native output')
    except BaseException:
        traceback.print_exc()
        raise
    else:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
