"""Freeze load-only matched one-block layouts and real planner prefixes from saved captures."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp
from sglang.srt.managers.pb_oeplb.paper_planner import build_swap_plan, compute_headroom

LAYERS = (24, 28, 44, 71)
RANKS, WIDTH, BLOCK = 8, 16, 128
EXPERTS = RANKS * WIDTH


def digest(mapping):
    return hashlib.sha256(np.asarray(mapping, dtype='<i4').tobytes()).hexdigest()


def capture(folder, layer, sample, tokens=1024):
    raw = np.zeros(EXPERTS, dtype=np.int64)
    capture_hash = hashlib.sha256()
    for rank in range(RANKS):
        path = folder / f'layer{layer}-f{sample}-r{rank}.pt'
        capture_hash.update(hashlib.sha256(path.read_bytes()).digest())
        item = torch.load(path, map_location='cpu', weights_only=True)
        ids = item['ids'].long()
        if (ids.ndim != 2 or ids.shape[1] != 8 or ids.shape != item['gates'].shape
                or item['hidden'].shape != item['output'].shape
                or item['hidden'].shape[0] != ids.shape[0]
                or ((ids < -1) | (ids >= EXPERTS)).any()):
            raise ValueError(f'Invalid captured rank {layer}/{sample}/{rank}')
        raw += torch.bincount(ids[ids >= 0], minlength=EXPERTS).numpy()
        if sum(item['global_tokens']) != tokens:
            raise ValueError('Captured token count differs from requested cohort')
    if raw.sum() != tokens*8:
        raise ValueError('Captured global top-k count differs')
    return raw, capture_hash.hexdigest()


def solve_layout(blocks, a, b, peak):
    """Assign the integer block histogram with a unique source maximum."""
    values, counts = np.unique(blocks, return_counts=True)
    size = len(values)
    src, dst = a // WIDTH, b // WIDTH
    lower = np.zeros((RANKS, size))
    lower[src, np.searchsorted(values, blocks[a])] = 1
    lower[dst, np.searchsorted(values, blocks[b])] = 1
    matrix, lo, hi = [], [], []
    for value_index, count in enumerate(counts):
        row = np.zeros((RANKS, size)); row[:, value_index] = 1
        matrix.append(row.ravel()); lo.append(count); hi.append(count)
    for rank in range(RANKS):
        row = np.zeros((RANKS, size)); row[rank] = 1
        matrix.append(row.ravel()); lo.append(WIDTH); hi.append(WIDTH)
        row = np.zeros((RANKS, size)); row[rank] = values
        limit = peak if rank == src else peak - (2 if rank == dst else 1)
        matrix.append(row.ravel()); lo.append(peak if rank == src else 0); hi.append(limit)
    result = milp(np.zeros(RANKS * size), integrality=np.ones(RANKS * size),
                  bounds=Bounds(lower.ravel(), np.full(RANKS * size, WIDTH)),
                  constraints=LinearConstraint(np.asarray(matrix), lo, hi),
                  options={'time_limit': 1.0})
    if result.x is None:
        return None, result.message
    allocation = np.rint(result.x).astype(int).reshape(RANKS, size)
    if (allocation < lower).any() or not np.array_equal(allocation.sum(0), counts) or not (allocation.sum(1) == WIDTH).all():
        return None, 'No verified integer solution'
    allocation[src, np.searchsorted(values, blocks[a])] -= 1
    allocation[dst, np.searchsorted(values, blocks[b])] -= 1
    mapping = np.full(EXPERTS, -1, dtype=int); mapping[a] = a; mapping[b] = b
    for i, value in enumerate(values):
        experts = iter(x for x in np.flatnonzero(blocks == value) if x not in (a, b))
        for rank in range(RANKS):
            empty = np.flatnonzero(mapping[rank*WIDTH:(rank+1)*WIDTH] < 0) + rank*WIDTH
            for slot in empty[:allocation[rank, i]]:
                mapping[slot] = next(experts)
    after = mapping.copy(); after[a], after[b] = after[b], after[a]
    before_loads = blocks[mapping].reshape(RANKS, WIDTH).sum(1)
    after_loads = blocks[after].reshape(RANKS, WIDTH).sum(1)
    if (not np.array_equal(np.sort(mapping), np.arange(EXPERTS)) or before_loads[src] != peak
            or before_loads.max() != peak or after_loads.max() != peak-1
            or blocks[a]-blocks[b] != 1):
        return None, 'Independent complete-layout gate failed'
    return mapping, 'verified'


def plan_sample(raw, layer, sample, capture_sha):
    blocks = (raw + BLOCK - 1) // BLOCK
    pairs = [(int(a), int(b)) for a in np.flatnonzero(blocks == 2)
             for b in np.flatnonzero(blocks == 1) if a//WIDTH != b//WIDTH]
    if not pairs:
        pairs = [(int(a), int(b)) for a in range(EXPERTS) for b in range(EXPERTS)
                 if blocks[a]-blocks[b] == 1 and a//WIDTH != b//WIDTH]
    layouts, failures = [], []
    if pairs:
        a, b = pairs[0]
        near = math.ceil(blocks.sum()/RANKS)+1
        high = int(blocks[a]+sum(sorted((int(blocks[x]) for x in range(EXPERTS) if x not in (a,b)), reverse=True)[:WIDTH-1]))
        targets = {'near': list(range(near, min(near+4, high+1))),
                   'high': list(range(high, max(high-4, near-1), -1)),
                   'mid': sorted(range(near, high+1), key=lambda m: abs(m-(near+high)/2))[:5]}
        used = set()
        for background, candidates in targets.items():
            for target in candidates:
                if target in used:
                    continue
                mapping, status = solve_layout(blocks, a, b, target)
                if mapping is None:
                    failures.append(dict(background=background, target_peak_blocks=target, status=status)); continue
                after = mapping.copy(); after[a], after[b] = after[b], after[a]
                layouts.append(dict(background=background, logical_a=a, logical_b=b, slot_a=a, slot_b=b,
                                    src_rank=a//WIDTH, dst_rank=b//WIDTH, before=mapping.tolist(), after=after.tolist(),
                                    before_sha=digest(mapping), after_sha=digest(after), before_peak_blocks=target,
                                    after_peak_blocks=target-1, before_peak_mean=float(target*RANKS/blocks.sum()),
                                    after_peak_mean=float((target-1)*RANKS/blocks.sum())))
                used.add(target); break
    padded = blocks*BLOCK; mapping = np.arange(EXPERTS)
    plan = build_swap_plan(padded[None,:], mapping[None,:], RANKS, BLOCK, 300, tolerance=0)
    prefixes = []
    for step in range(len(plan.swaps)+1):
        if step:
            op = plan.swaps[step-1]; a, b = op.phys_slot_a, op.phys_slot_b
            if (mapping[a], mapping[b]) != (op.logical_a, op.logical_b):
                raise ValueError('Planner order does not match prefix mapping')
            mapping[a], mapping[b] = mapping[b], mapping[a]
        head = compute_headroom(padded[mapping][None,:], RANKS, BLOCK, 0)
        prefixes.append(dict(step=step, mapping=mapping.tolist(), layout_sha=digest(mapping),
                             padded_peak_mean=float(head.ratios[0]), padded_peak_rows=int(head.gpu_loads.max()),
                             headroom=float(head.normalized), remaining_blocks=int(head.remaining_blocks[0])))
    if not np.array_equal(mapping, plan.placement[0]):
        raise ValueError('Full planner placement mismatch')
    return dict(layer=layer, sample=sample, capture_sha=capture_sha, raw=raw.tolist(), blocks=blocks.tolist(),
                layouts=layouts, failed_layout_attempts=failures, prefixes=prefixes, total_swaps=len(plan.swaps),
                plan_steps=plan.steps, plan_checks=plan.checks, stop_reason=plan.stop_reason,
                budget_truncated=plan.stop_reason=='budget')


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)


def prepare(capture_folder, private_out, public_out, tokens=1024):
    private_out.mkdir(parents=True, exist_ok=False); public_out.mkdir(parents=True, exist_ok=False)
    samples = []; pairs = []; prefixes = []; coverage = []
    for layer in LAYERS:
        for sample in range(12):
            raw, capture_sha = capture(capture_folder, layer, sample, tokens)
            row = plan_sample(raw, layer, sample, capture_sha); samples.append(row)
            meta = dict(layer=layer, sample=sample, capture_sha=capture_sha)
            for layout in row['layouts']:
                pairs.append(dict(**meta, **{k:v for k,v in layout.items() if k not in ('before','after')}))
            for prefix in row['prefixes']:
                prefixes.append(dict(**meta, **{k:v for k,v in prefix.items() if k!='mapping'},
                                     total_swaps=row['total_swaps'], plan_steps=row['plan_steps'], plan_checks=row['plan_checks'],
                                     stop_reason=row['stop_reason'], budget_truncated=row['budget_truncated']))
            coverage.append(dict(**meta, feasible_backgrounds=len(row['layouts']), backgrounds=' '.join(x['background'] for x in row['layouts']),
                                 attempted_failures=len(row['failed_layout_attempts']), total_swaps=row['total_swaps']))
            print(layer, sample, len(row['layouts']), row['total_swaps'], flush=True)
    body = json.dumps(samples, separators=(',',':'))
    (private_out/'plans.json').write_text(body+'\n'); plan_sha = hashlib.sha256(body.encode()).hexdigest()
    write_csv(public_out/'matched-layouts.csv', pairs); write_csv(public_out/'prefix-layouts.csv', prefixes); write_csv(public_out/'coverage.csv', coverage)
    (public_out/'provenance.md').write_text(f'CPU-only frozen layouts from all 384 saved rank files, 48 layer-inputs, {tokens} actual Prefill tokens, EP8 and block 128. The integer assignment uses block counts only, with identical expert IDs and original physical slots across each input/layer background, verified exact one-block source transfer and peak decrease. No latency used. Full true planner ordered prefixes from Identity with tolerance zero and budget 300. Private plan SHA256 {plan_sha}; raw tensors and complete layouts stay private. No measured replay latency in this archive.\n')
    print('Frozen', len(samples), 'layer-inputs', len(pairs), 'matched layouts', len(prefixes), 'prefixes, SHA', plan_sha, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True); p.add_argument('--private-out', type=Path, required=True); p.add_argument('--public-out', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=1024)
    a=p.parse_args(); torch.set_num_threads(2); prepare(a.capture,a.private_out,a.public_out,a.tokens)
