"""Capture and replay one real layer input in memory, then restore Identity."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from sglang.srt.distributed.parallel_state import get_moe_ep_group
from sglang.srt.layers.moe.token_dispatcher.deepep import normal_expert_alignment
from sglang.srt.managers.pb_oeplb.paper_planner import build_swap_plan, compute_headroom
from sglang.srt.models.b300_local081_helpers import (
    NAMES, all_ok, collect_identity_weights, emit, install_mapping,
    mapping_sha, measured_pair, received, raw_bytes,
)

ROOT = Path(os.environ['B300_NEAR_LAYER_DIR'])
TOKENS = int(os.environ['B300_LOCAL081_TOKENS'])
LIMIT = int(os.environ['B300_NEAR_SAMPLE_LIMIT'])
COUNTS = dict.fromkeys(map(int, os.environ.get('B300_NEAR_LAYERS', '24,28,44,71').split(',')), 0)


def capture_digest(tensors, global_tokens, group, device):
    digest = hashlib.sha256()
    digest.update(json.dumps(list(global_tokens)).encode())
    for tensor in tensors:
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(raw_bytes(tensor).cpu().numpy().tobytes())
    local = torch.tensor(list(digest.digest()), dtype=torch.uint8, device=device)
    gathered = torch.empty(8 * 32, dtype=torch.uint8, device=device)
    dist.all_gather_into_tensor(gathered, local, group=group.device_group)
    rank_hashes = [bytes(row).hex() for row in gathered.cpu().reshape(8, 32).tolist()]
    return hashlib.sha256(gathered.cpu().numpy().tobytes()).hexdigest(), rank_hashes


def prefix_plan(raw):
    blocks = (raw + 127) // 128
    padded = blocks * 128
    mapping = np.arange(128)
    plan = build_swap_plan(padded[None, :], mapping[None, :], 8, 128, 300, tolerance=0)
    prefixes = []
    for step in range(len(plan.swaps) + 1):
        if step:
            op = plan.swaps[step - 1]
            a, b = op.phys_slot_a, op.phys_slot_b
            if (mapping[a], mapping[b]) != (op.logical_a, op.logical_b):
                raise ValueError('Planner ordered logical IDs differ from current map')
            mapping[a], mapping[b] = mapping[b], mapping[a]
        head = compute_headroom(padded[mapping][None, :], 8, 128, 0)
        prefixes.append(dict(step=step, mapping=mapping.tolist(), layout_sha=mapping_sha(mapping),
                             padded_peak_mean=float(head.ratios[0]), padded_peak_rows=int(head.gpu_loads.max()),
                             headroom=float(head.normalized), remaining_blocks=int(head.remaining_blocks[0])))
    if not np.array_equal(mapping, plan.placement[0]):
        raise ValueError('Full planner map differs from applied ordered prefix')
    return dict(raw=raw.tolist(), blocks=blocks.tolist(), prefixes=prefixes,
                total_swaps=len(plan.swaps), plan_steps=plan.steps, plan_checks=plan.checks,
                stop_reason=plan.stop_reason, budget_truncated=plan.stop_reason == 'budget',
                ordered_swaps=[op._asdict() for op in plan.swaps])


@torch.no_grad()
def replay(block, hidden, topk, batch):
    layer = block.layer_id
    if (layer not in COUNTS or COUNTS[layer] >= LIMIT or not (ROOT/'armed').exists()
            or not batch.is_extend_in_batch or sum(batch.global_num_tokens_cpu or ()) != TOKENS):
        return block.experts(hidden_states=hidden, topk_output=topk)
    group = get_moe_ep_group()
    rank, device = group.rank_in_group, hidden.device
    if group.world_size != 8 or normal_expert_alignment() != 128:
        raise RuntimeError('Actual EP8 and DeepEP block 128 required')
    sample = COUNTS[layer]
    COUNTS[layer] += 1
    frozen = hidden.detach().clone()
    routes = topk._replace(topk_ids=topk.topk_ids.detach().clone(), topk_weights=topk.topk_weights.detach().clone())
    ids = routes.topk_ids.long()
    valid = (hidden.shape[0] in (0, TOKENS) and ids.shape == (hidden.shape[0], 8)
             and bool(((ids >= -1) & (ids < 128)).all()))
    if not all_ok(valid, device, group):
        raise RuntimeError('Full unsplit per-rank layer input or logical routes invalid')
    counts = torch.bincount(ids[ids >= 0], minlength=128)
    dist.all_reduce(counts, group=group.device_group)
    raw = counts.cpu().numpy()
    if raw.sum() != TOKENS * 8:
        raise RuntimeError('Actual top-k route count differs from full request')
    original = block.experts(hidden_states=hidden, topk_output=topk).clone()
    capture_sha, rank_hashes = capture_digest((frozen, routes.topk_ids, routes.topk_weights, original),
                                             batch.global_num_tokens_cpu, group, device)
    plan = prefix_plan(raw)
    encoded = json.dumps(plan, separators=(',', ':')).encode()
    sha = hashlib.sha256(encoded).digest()
    local = torch.tensor(list(sha), dtype=torch.uint8, device=device)
    gathered = torch.empty(256, dtype=torch.uint8, device=device)
    dist.all_gather_into_tensor(gathered, local, group=group.device_group)
    if not bool((gathered.reshape(8, 32) == local).all()):
        raise RuntimeError('All-rank actual planner outputs differ')
    plan.update(layer=layer, sample=sample, capture_sha=capture_sha)
    if rank == 0:
        emit(ROOT/'plans.jsonl', plan)
        emit(ROOT/'capture-digests.jsonl', dict(layer=layer, sample=sample, capture_sha=capture_sha,
             rank_sha256=rank_hashes, global_tokens=list(batch.global_num_tokens_cpu)))
    padded = np.asarray(plan['blocks'], dtype=np.int64) * 128
    params = {name: p.data for name, p in block.experts.named_parameters()}
    valid = set(params) == NAMES and all(p.shape[0] == 16 for p in params.values())
    valid = valid and all(params[name].dtype == torch.float8_e4m3fn for name in ('w13_weight', 'w2_weight'))
    if not all_ok(valid, device, group):
        raise RuntimeError('Actual live FP8 experts and scales required')
    catalog = collect_identity_weights(params, device, group)
    meta = dict(layer=layer, sample=sample, capture_sha=capture_sha, mode='prefix', rank_count=8, alignment=128,
                trigger_rank_context_matches=True)
    completed = 0
    try:
        prefixes = plan['prefixes']
        for step in range(1, len(prefixes)):
            measured_pair(block, frozen, routes, original, padded, params, catalog, group,
                          prefixes[0]['mapping'], prefixes[step]['mapping'], f'direct:{step}', meta)
            completed += 1
            if step > 1:
                measured_pair(block, frozen, routes, original, padded, params, catalog, group,
                              prefixes[step-1]['mapping'], prefixes[step]['mapping'], f'increment:{step}', meta)
                completed += 1
    finally:
        install_mapping(params, catalog, np.arange(128), device, group)
    if rank == 0:
        emit(ROOT/'checked.jsonl', dict(**meta, actual_pairs=completed, restored=True,
             verified_weight_and_scale_bytes=True, verified_actual_deepep_rows=True,
             verified_frozen_logical_routes=True, actual_forward_tokens=TOKENS,
             actual_routes=int(raw.sum()), actual_background_order=''))
    return original
