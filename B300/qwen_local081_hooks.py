"""Replay frozen saved Qwen layer inputs with independently prepared layouts."""
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.distributed.parallel_state import get_moe_ep_group
from sglang.srt.layers.moe.token_dispatcher.deepep import normal_expert_alignment
from sglang.srt.models.b300_near_layer_prior_hooks import (
    NAMES, all_ok, emit, measure, raw_bytes, received, reduce_values, remap,
)

ROOT = Path(os.environ['B300_NEAR_LAYER_DIR'])
CAPTURE = Path(os.environ['B300_LOCAL081_CAPTURE'])
MODE = os.environ['B300_LOCAL081_MODE']
TOKENS = int(os.environ.get('B300_LOCAL081_TOKENS','1024'))
LAYERS = (24,28,44,71)
PLANS = {}
if MODE != 'capture':
    PLAN = Path(os.environ['B300_LOCAL081_PLAN']).read_text().strip()
    if hashlib.sha256(PLAN.encode()).hexdigest() != os.environ['B300_LOCAL081_PLAN_SHA']:
        raise ValueError('Frozen LOCAL-081 plan digest differs')
    PLANS = {(row['layer'], row['sample']): row for row in json.loads(PLAN)}
COUNTS = dict.fromkeys(LAYERS,0)
RANKS, WIDTH, BLOCK, REPEATS = 8, 16, 128, 10
EXPERTS = RANKS * WIDTH
BACKGROUND_ORDERS = tuple(permutations(('near','mid','high')))


def mapping_sha(mapping):
    return hashlib.sha256(np.asarray(mapping, dtype='<i4').tobytes()).hexdigest()


def collect_identity_weights(params, device, group):
    """Gather the actual Identity expert bytes once, outside timing."""
    catalog = {}
    for name in sorted(params):
        local = raw_bytes(params[name]).reshape(-1)
        size = [local.numel(),params[name].element_size()]
        if reduce_values(size,device,group,dist.ReduceOp.MIN)!=reduce_values(size,device,group,dist.ReduceOp.MAX):
            raise RuntimeError('Expert catalog byte counts or dtype sizes differ across ranks')
        full = torch.empty(local.numel()*RANKS, dtype=torch.uint8, device=device)
        dist.all_gather_into_tensor(full, local, group=group.device_group)
        full = full.reshape(EXPERTS, -1)
        lo = group.rank_in_group*WIDTH
        if not all_ok(torch.equal(full[lo:lo+WIDTH].reshape(-1), local), device, group):
            raise RuntimeError('Actual Identity expert catalog differs from live weights')
        catalog[name] = full
    return catalog


def install_mapping(params, catalog, mapping, device, group):
    """Set and verify all local weight and scale bytes, outside timing."""
    if not np.array_equal(np.sort(mapping), np.arange(EXPERTS)):
        raise ValueError('Expected one logical expert per physical slot')
    lo = group.rank_in_group*WIDTH
    selected = torch.as_tensor(mapping[lo:lo+WIDTH], device=device, dtype=torch.long)
    ok = True
    for name in sorted(params):
        tensor = params[name]
        expected = catalog[name].index_select(0, selected)
        tensor.copy_(expected.reshape(-1).view(tensor.dtype).reshape(tensor.shape))
        ok = ok and torch.equal(raw_bytes(tensor).reshape(-1), expected.reshape(-1))
    torch.cuda.synchronize(device)
    if not all_ok(ok, device, group):
        raise RuntimeError('Live expert and inverse-scale bytes differ from frozen map')


def measured_pair(block, hidden, topk, reference, padded, params, catalog, group,
                  before, after, label, meta):
    device = hidden.device
    maps = (np.asarray(before, dtype=np.int64), np.asarray(after, dtype=np.int64))
    routes = tuple(remap(topk, mapping) for mapping in maps)
    ids = topk.topk_ids.long()
    for mapping, route in zip(maps, routes):
        logical = torch.as_tensor(mapping, device=device)[route.topk_ids.long().clamp_min(0)]
        if not all_ok(torch.equal(logical[ids>=0], ids[ids>=0]) and torch.equal(route.topk_weights, topk.topk_weights), device, group):
            raise RuntimeError('Frozen logical IDs or gates changed')
    expected = tuple(padded[mapping] for mapping in maps)
    warm = {}
    for side in (0,1):
        install_mapping(params, catalog, maps[side], device, group)
        _, warm[side] = measure(block.experts, hidden, routes[side], expected[side], reference, group)
    for repeat in range(REPEATS):
        order = (0,1) if repeat%2==0 else (1,0)
        measured = {}
        for side in order:
            install_mapping(params, catalog, maps[side], device, group)
            measured[side], _ = measure(block.experts, hidden, routes[side], expected[side], reference, group, warm[side])
        if group.rank_in_group == 0:
            old, new = measured[0], measured[1]
            row = dict(**meta, pair=label, repeat=repeat, order='AB' if repeat%2==0 else 'BA',
                       before_sha=mapping_sha(maps[0]), after_sha=mapping_sha(maps[1]),
                       before_peak_rows=int(expected[0].reshape(RANKS,WIDTH).sum(1).max()),
                       after_peak_rows=int(expected[1].reshape(RANKS,WIDTH).sum(1).max()),
                       wall_saving_us=old['wall_us']-new['wall_us'], cuda_saving_us=old['cuda_us']-new['cuda_us'],
                       **{'before_'+k:v for k,v in old.items()}, **{'after_'+k:v for k,v in new.items()})
            emit(ROOT/'pairs.jsonl', row)


@torch.no_grad()
def replay(block, hidden, topk, batch):
    layer = block.layer_id
    if (layer not in COUNTS or COUNTS[layer]>=12 or not (ROOT/'armed').exists()
            or not batch.is_extend_in_batch or sum(batch.global_num_tokens_cpu or ()) != TOKENS):
        return block.experts(hidden_states=hidden, topk_output=topk)
    group = get_moe_ep_group(); rank = group.rank_in_group; device = hidden.device
    if group.world_size != RANKS or normal_expert_alignment() != BLOCK:
        raise RuntimeError('Saved replay requires actual EP8 normal DeepEP block 128')
    sample = COUNTS[layer]; COUNTS[layer] += 1
    if MODE == 'capture':
        ids=topk.topk_ids.long()
        if not all_ok(bool(((ids>=-1)&(ids<EXPERTS)).all()),device,group):
            raise RuntimeError('Unexpected captured logical route IDs')
        counts=torch.bincount(ids[ids>=0],minlength=EXPERTS)
        dist.all_reduce(counts,group=group.device_group)
        if int(counts.sum())!=TOKENS*8:
            raise RuntimeError('Actual capture top-k count differs from Prefill tokens')
        frozen_hidden=hidden.detach().clone();frozen_ids=topk.topk_ids.detach().clone();frozen_gates=topk.topk_weights.detach().clone()
        original=block.experts(hidden_states=hidden,topk_output=topk)
        torch.save(dict(hidden=frozen_hidden.cpu(),ids=frozen_ids.cpu(),gates=frozen_gates.cpu(),
                        output=original.detach().cpu(),global_tokens=batch.global_num_tokens_cpu),ROOT/f'layer{layer}-f{sample}-r{rank}.pt')
        if rank==0:
            emit(ROOT/'checked.jsonl',dict(layer=layer,sample=sample,rank_count=RANKS,alignment=BLOCK,
                                           actual_forward_tokens=TOKENS,routes=int(counts.sum()),capture_complete=True))
        return original
    plan = PLANS[layer, sample]
    saved = torch.load(CAPTURE/f'layer{layer}-f{sample}-r{rank}.pt', map_location='cpu', weights_only=True)
    frozen = saved['hidden'].to(device); reference = saved['output'].to(device)
    frozen_topk = topk._replace(topk_ids=saved['ids'].to(device), topk_weights=saved['gates'].to(device))
    context_matches = all_ok(frozen.shape==hidden.shape and list(saved['global_tokens'])==list(batch.global_num_tokens_cpu),device,group)
    # Only saved hidden, IDs and coefficients enter timed experts calls.
    # Normal DeepEP dispatch reads IDs and weights from StandardTopKOutput.
    counts = torch.bincount(frozen_topk.topk_ids.long()[frozen_topk.topk_ids>=0], minlength=EXPERTS)
    dist.all_reduce(counts, group=group.device_group)
    if not np.array_equal(counts.cpu().numpy(), plan['raw']):
        raise RuntimeError('Saved actual routes differ from frozen CPU plan')
    padded = np.asarray(plan['blocks'], dtype=np.int64)*BLOCK
    original = block.experts(hidden_states=hidden, topk_output=topk).clone()
    params = {name:p.data for name,p in block.experts.named_parameters()}
    valid = set(params)==NAMES and all(p.shape[0]==WIDTH for p in params.values())
    valid = valid and all(params[n].dtype==torch.float8_e4m3fn for n in ('w13_weight','w2_weight'))
    if not all_ok(valid,device,group):
        raise RuntimeError('Actual live FP8 routed expert tensors unavailable')
    catalog = collect_identity_weights(params, device, group)
    meta = dict(layer=layer, sample=sample, capture_sha=plan['capture_sha'], mode=MODE, rank_count=RANKS, alignment=BLOCK,
                trigger_rank_context_matches=context_matches)
    completed = 0
    observed_backgrounds = []
    try:
        if MODE == 'matched':
            by_background={pair['background']:pair for pair in plan['layouts']}
            order=[background for background in BACKGROUND_ORDERS[sample%6] if background in by_background]
            for position,background in enumerate(order):
                pair=by_background[background]
                pair_meta=dict(**meta,background_order=' '.join(order),background_position=position)
                measured_pair(block, frozen, frozen_topk, reference, padded, params, catalog, group,
                              pair['before'], pair['after'], 'matched:'+background, pair_meta)
                observed_backgrounds.append(background)
                completed += 1
        elif MODE == 'prefix':
            prefixes = plan['prefixes']
            for step in range(1,len(prefixes)):
                measured_pair(block, frozen, frozen_topk, reference, padded, params, catalog, group,
                              prefixes[0]['mapping'], prefixes[step]['mapping'], f'direct:{step}', meta)
                completed += 1
                if step > 1:
                    measured_pair(block, frozen, frozen_topk, reference, padded, params, catalog, group,
                                  prefixes[step-1]['mapping'], prefixes[step]['mapping'], f'increment:{step}', meta)
                    completed += 1
        else:
            raise ValueError('Unknown frozen replay mode')
    finally:
        install_mapping(params, catalog, np.arange(EXPERTS), device, group)
    if rank == 0:
        emit(ROOT/'checked.jsonl', dict(**meta, actual_pairs=completed, restored=True, verified_weight_and_scale_bytes=True,
                                       verified_actual_deepep_rows=True, verified_frozen_logical_routes=True,
                                       actual_background_order=' '.join(observed_backgrounds)))
    return original
