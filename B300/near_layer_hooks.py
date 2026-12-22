"""Opt-in diagnostic replay of actual Qwen FP8 MoE inputs on all eight EP ranks.

Only used in an isolated Identity service. The original forward result and
expert weights are restored before returning to the model. Timing covers the
actual experts module (DeepEP dispatch, both projections, combine).
"""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.distributed.parallel_state import get_moe_ep_group
from sglang.srt.layers.moe.token_dispatcher.deepep import normal_expert_alignment
from sglang.srt.managers.pb_oeplb.paper_planner import build_swap_plan

ROOT = Path(os.environ['B300_NEAR_LAYER_DIR'])
LAYERS = tuple(map(int, os.environ['B300_NEAR_LAYERS'].split(',')))
COUNTS = dict.fromkeys(LAYERS, 0)
SAMPLE_LIMIT = int(os.environ.get("B300_NEAR_SAMPLE_LIMIT", "3"))
if not 1 <= SAMPLE_LIMIT <= 12:
    raise ValueError("Near-layer forward limit must be between 1 and 12")
NAMES = {'w13_weight', 'w2_weight', 'w13_weight_scale_inv', 'w2_weight_scale_inv'}
REPEATS = 6
_received = None
_replay = False


def received(counts):
    global _received
    if _replay:
        _received = tuple(counts)


def raw_bytes(t):
    return t.detach().contiguous().view(torch.uint8)


def byte_equal(a, b):
    return torch.equal(raw_bytes(a), raw_bytes(b))


def reduce_values(values, device, group, op):
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=op, group=group.device_group)
    return t.tolist()


def all_ok(ok, device, group):
    return reduce_values([int(ok)], device, group, dist.ReduceOp.MIN)[0] == 1


def distribution(row):
    loads = row.reshape(8, 16).sum(axis=1)
    return float(loads.max() / loads.mean()), int(loads.max()), int(loads.sum())


def remap(topk, mapping):
    inverse = torch.as_tensor(np.argsort(mapping), device=topk.topk_ids.device)
    ids = topk.topk_ids
    return topk._replace(topk_ids=torch.where(ids >= 0, inverse[ids.long().clamp_min(0)], ids).to(ids.dtype))


def exchange(params, op, group):
    """Get the live source bytes for both slots, outside the timed region."""
    local = {}
    for name, tensor in params.items():
        a, b = op.phys_slot_a % 16, op.phys_slot_b % 16
        buf_a = torch.empty_like(tensor[a], memory_format=torch.contiguous_format)
        buf_b = torch.empty_like(tensor[b], memory_format=torch.contiguous_format)
        if group.rank_in_group == op.rank_a:
            buf_a.copy_(tensor[a])
        if group.rank_in_group == op.rank_b:
            buf_b.copy_(tensor[b])
        dist.broadcast(raw_bytes(buf_a), src=group.ranks[op.rank_a], group=group.device_group)
        dist.broadcast(raw_bytes(buf_b), src=group.ranks[op.rank_b], group=group.device_group)
        if group.rank_in_group == op.rank_a:
            local[name] = (a, buf_a, buf_b)
        if group.rank_in_group == op.rank_b:
            local[name] = (b, buf_b, buf_a)
    return local


def install(params, local, side, device, group):
    for name, (slot, before, after) in local.items():
        params[name][slot].copy_((before, after)[side])
    torch.cuda.synchronize(device)
    ok = all(byte_equal(params[name][slot], (before, after)[side])
             for name, (slot, before, after) in local.items())
    if not all_ok(ok, device, group):
        raise RuntimeError('near-layer live slot byte audit failed')


def measure(experts, hidden, topk, expected, ref, group, repeat_ref=None):
    global _received, _replay
    device = hidden.device
    # Independent input copies and barriers are outside the timed region.
    x = hidden.clone()
    routes = topk._replace(topk_ids=topk.topk_ids.clone(), topk_weights=topk.topk_weights.clone())
    torch.cuda.synchronize(device)
    dist.barrier(group=group.device_group)
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    _received, _replay = None, True
    start.record()
    host = time.perf_counter_ns()
    try:
        result = experts(x, routes)
        end.record()
        torch.cuda.synchronize(device)
        wall_us = (time.perf_counter_ns() - host) / 1000
    finally:
        _replay = False
    gpu_us = start.elapsed_time(end) * 1000
    expected_local = tuple(expected[group.rank_in_group*16:(group.rank_in_group+1)*16])
    if not all_ok(_received == expected_local, device, group):
        raise RuntimeError('near-layer actual DeepEP padded counts differ from replay plan')
    if not all_ok(result.shape == ref.shape and bool(torch.isfinite(result).all()), device, group):
        raise RuntimeError('near-layer invalid output')
    diff = result.float() - ref.float()
    max_abs = float(diff.abs().max()) if diff.numel() else 0.0
    maxima = reduce_values([wall_us, gpu_us, max_abs], device, group, dist.ReduceOp.MAX)
    sums = reduce_values([int((result != ref).sum()), result.numel(), float(diff.square().sum()),
                          float(ref.float().square().sum())], device, group, dist.ReduceOp.SUM)
    repeat_diff = None if repeat_ref is None else int(reduce_values(
        [int((result != repeat_ref).sum())], device, group, dist.ReduceOp.SUM)[0])
    metrics = dict(wall_us=maxima[0], cuda_us=maxima[1], max_abs=maxima[2],
                   differing=int(sums[0]), elements=int(sums[1]), rel_l2=float(np.sqrt(sums[2]/max(sums[3],1e-30))),
                   same_layout_differing=repeat_diff)
    return metrics, result.detach().clone() if repeat_ref is None else None


def emit(path, row):
    with path.open('a') as fp:
        print(json.dumps(row, allow_nan=False), file=fp, flush=True)


@torch.no_grad()
def replay(block, hidden, topk, batch):
    layer = block.layer_id
    if (layer not in COUNTS or COUNTS[layer] >= SAMPLE_LIMIT or not (ROOT/'armed').exists() or not batch.is_extend_in_batch
            or sum(batch.global_num_tokens_cpu or ()) < 1024):
        return block.experts(hidden_states=hidden, topk_output=topk)
    group = get_moe_ep_group()
    if group.world_size != 8 or normal_expert_alignment() != 128:
        raise RuntimeError('near layer requires actual EP8 normal DeepEP alignment 128')
    rank = group.rank_in_group
    sample = COUNTS[layer]
    COUNTS[layer] += 1
    device = hidden.device
    frozen = hidden.detach().clone()
    topk = topk._replace(topk_ids=topk.topk_ids.detach().clone(), topk_weights=topk.topk_weights.detach().clone())
    ids = topk.topk_ids.long()
    if not all_ok(bool(((ids >= -1) & (ids < 128)).all()), device, group):
        raise RuntimeError('near-layer unexpected actual route IDs')
    counts = torch.bincount(ids[ids >= 0], minlength=128)
    dist.all_reduce(counts, group=group.device_group)
    raw = counts.cpu().numpy()
    if not raw.sum():
        raise RuntimeError('near-layer empty active route')
    padded = ((raw + 127)//128)*128
    mapping = np.arange(128)
    plan = build_swap_plan(padded[None,:], mapping[None,:], 8, 128, 300, tolerance=0)
    # The original expert call is preserved. All replays use the saved input.
    original = block.experts(hidden_states=hidden, topk_output=topk).clone()
    torch.save(dict(hidden=frozen.cpu(), ids=topk.topk_ids.cpu(), gates=topk.topk_weights.cpu(),
                    output=original.cpu(), global_tokens=batch.global_num_tokens_cpu), ROOT/f'layer{layer}-f{sample}-r{rank}.pt')
    params = {name: p.data for name,p in block.experts.named_parameters()}
    valid = set(params) == NAMES and all(p.shape[0] == 16 for p in params.values())
    if not all_ok(valid, device, group):
        raise RuntimeError('near-layer missing live routed FP8 matrices or scales')
    if not all_ok(all(params[n].dtype == torch.float8_e4m3fn for n in ('w13_weight','w2_weight')),device,group):
        raise RuntimeError('near-layer non-FP8 live weights')
    backups = {name: p.clone() for name,p in params.items()}
    if rank == 0:
        emit(ROOT/'samples.jsonl', dict(layer=layer, sample=sample, routes=int(raw.sum()),
             global_tokens=sum(batch.global_num_tokens_cpu), raw_skew=distribution(raw)[0],
             padded_skew=distribution(padded)[0], planned_swaps=len(plan.swaps), steps=plan.steps, stop_reason=plan.stop_reason))
    try:
        for index,op in enumerate(plan.swaps):
            a,b = op.phys_slot_a,op.phys_slot_b
            if (mapping[a],mapping[b]) != (op.logical_a,op.logical_b):
                raise RuntimeError('near-layer ordered plan does not match replay placement')
            nextmap = mapping.copy()
            nextmap[a],nextmap[b] = nextmap[b],nextmap[a]
            pair_counts = (padded[mapping],padded[nextmap])
            pair_routes = (remap(topk,mapping),remap(topk,nextmap))
            for p, route in zip((mapping,nextmap),pair_routes):
                logical = torch.as_tensor(p,device=device)[route.topk_ids.long().clamp_min(0)]
                if not all_ok(torch.equal(logical[ids>=0],ids[ids>=0]) and torch.equal(route.topk_weights,topk.topk_weights),device,group):
                    raise RuntimeError('near-layer logical routes or coefficients changed')
            local = exchange(params,op,group)
            # Warm each layout once; then interleave AB/BA. Each repetition
            # is measured independently with the same exact live tensor bytes.
            warm = {}
            for side in (0,1):
                install(params,local,side,device,group)
                _, warm[side] = measure(block.experts,frozen,pair_routes[side],pair_counts[side],original,group)
            for rep in range(REPEATS):
                rows = {}
                for side in ((0,1) if rep%2==0 else (1,0)):
                    install(params,local,side,device,group)
                    rows[side], _ = measure(block.experts,frozen,pair_routes[side],pair_counts[side],original,group,warm[side])
                if rank == 0:
                    before,after = rows[0],rows[1]
                    meta=dict(layer=layer,sample=sample,swap=index+1,total_swaps=len(plan.swaps),
                              final_step=index+1==len(plan.swaps),repeat=rep,order='AB' if rep%2==0 else 'BA',
                              raw_before=distribution(raw[mapping])[0],raw_after=distribution(raw[nextmap])[0],
                              padded_before=distribution(pair_counts[0])[0],padded_after=distribution(pair_counts[1])[0],
                              raw_peak_before=distribution(raw[mapping])[1],raw_peak_after=distribution(raw[nextmap])[1],
                              padded_peak_before=distribution(pair_counts[0])[1],padded_peak_after=distribution(pair_counts[1])[1],
                              wall_saving_us=before['wall_us']-after['wall_us'],cuda_saving_us=before['cuda_us']-after['cuda_us'])
                    emit(ROOT/'pairs.jsonl',dict(meta,**{'before_'+k:v for k,v in before.items()},**{'after_'+k:v for k,v in after.items()}))
            install(params,local,1,device,group)
            mapping=nextmap
    finally:
        for name,tensor in params.items():
            tensor.copy_(backups[name])
        torch.cuda.synchronize(device)
        restored=all(byte_equal(p,backups[name]) for name,p in params.items())
        if not all_ok(restored,device,group):
            raise RuntimeError('near-layer original weight restoration failed')
    if rank == 0:
        emit(ROOT/'checked.jsonl',dict(layer=layer,sample=sample,restored=True,swaps=len(plan.swaps),
                                     plan_steps=plan.steps,rank_count=8,alignment=128))
    return original
