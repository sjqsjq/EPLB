"""Replay the LOCAL-090 Book4096 capture using the exact LOCAL-083 CPU planner.

CUDA_VISIBLE_DEVICES='' python3 -B B300/qwen_screen_budget_audit.py \
    --private "$N" --out B300/results/q235-local090-budget-audit-01

Requires the original 12 NPZ windows and their matching 108-row screen report.
The report defaults to the private reports directory or B300/results. This
script never starts an inference service, collects routes, or applies swaps.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib
from itertools import combinations, zip_longest
import json
import os
from pathlib import Path
import sys
from types import FunctionType, ModuleType

import numpy as np

SCREEN = 'q235-local090-tolerance-screen-4096'
CAPTURE = 'q235-local084-tolerance-screen-4096'
MAP_FILES = {
    'historical-prebalance': 'q235-local083-prebalance-01/initial.json',
    'datafore': 'q235-calibration-01/datafore.json',
    'moetuner': 'q235-calibration-01/moetuner.json',
}
N_LAYERS, N_EXPERTS, GPUS, BUDGET = 94, 128, 8, 300
WARMUP, WINDOWS = 8, 12
TOLS = (0, 1, 2)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load_planner(private):
    """Import only the pinned planner and its SwapOp dependency, no SGLang init."""
    runtime = private / 'local083-tolerance-runtime'
    package = runtime / 'python/sglang'
    directory = Path('srt/managers/pb_oeplb')
    manifest = read(runtime / 'local083-source.json')
    hashes = {}
    for name in ('paper_planner.py', 'rebalancer.py'):
        key = str(directory / name)
        hashes[name] = sha((package / key).read_bytes())
        if manifest[key] != hashes[name]:
            raise ValueError(f'LOCAL-083 runtime changed: {name}')
    # rebalancer imports torch for type annotations. Keep the CPU job isolated.
    namespace = '_screen_' + hashes['paper_planner.py'][:16]
    stub = ModuleType(namespace)
    stub.__path__ = [str(package / directory)]
    sys.modules[namespace] = stub
    try:
        planner = importlib.import_module(namespace + '.paper_planner')
    finally:
        for key in (namespace, namespace + '.paper_planner', namespace + '.rebalancer'):
            sys.modules.pop(key, None)
    return planner, hashes


def read_inputs(private):
    folder = private / CAPTURE
    status = read(folder / 'status.json')
    audit = read(folder / 'audit.json')
    files = sorted((folder / 'windows').glob('*.npz'), key=lambda p: int(p.stem))
    if (status.get('action') != 'done' or status.get('windows') != WINDOWS
            or len({int(f.stem) for f in files}) != len(files) or len(files) != WINDOWS
            or not audit['active'] or audit['commits'] != 0):
        raise ValueError('Need the completed, unchanged Identity capture of 12 windows')
    shape = (N_LAYERS, N_EXPERTS)
    maps = {}
    for name, path in MAP_FILES.items():
        mapping = np.asarray(read(private / path)['physical_to_logical_map'])
        if (mapping.shape != shape or mapping.dtype.kind not in 'ui'
                or not np.all(np.sort(mapping, axis=1) == np.arange(N_EXPERTS))):
            raise ValueError('Invalid historical mapping')
        maps[name] = mapping
    windows = []
    for file in files:
        with np.load(file, allow_pickle=False) as w:
            rows = w['padded']
            blocks = np.broadcast_to(w['blocks'], (N_LAYERS,)).copy()
            samples = int(np.asarray(w['samples']).item())
            if (w['mapping'].shape != shape or not np.all(w['mapping'] == np.arange(N_EXPERTS))
                    or rows.shape != shape or rows.dtype.kind not in 'iu' or np.any(rows < 0)
                    or blocks.dtype.kind not in 'iu' or np.any(blocks <= 0)
                    or np.any(rows % blocks[:, None]) or samples <= 0):
                raise ValueError('Invalid Identity or padded-row capture')
            windows.append((int(file.stem), rows, blocks, samples))
    return maps, windows


def read_reference(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    index = {(r['mapping'], int(r['window']), int(r['tolerance'])): r for r in rows}
    if len(rows) != len(index) or len(index) != WINDOWS * len(MAP_FILES) * len(TOLS):
        raise ValueError('Expected all 108 distinct screen rows')
    return index


def termination_bound(physical, blocks):
    """Each success spends >=1 whole peak block. A failed layer never re-enters."""
    gpu = physical.reshape(len(physical), GPUS, -1).sum(axis=2, dtype=np.int64)
    lower_scaled = np.maximum(gpu.sum(axis=1), GPUS * physical.max(axis=1).astype(np.int64))
    whole = (GPUS * gpu.max(axis=1) - lower_scaled) // (GPUS * blocks)
    return int(whole.sum()) + len(physical) + 1


def traced_plan(planner, physical, mapping, blocks, budget, tolerance):
    """Observe one accept/reject bit per step without editing the pinned code."""
    original = planner.build_swap_plan
    first = original.__globals__['_first_improvement']
    bits = []

    def trace(*args, **kwargs):
        candidate, checks = first(*args, **kwargs)
        bits.append(candidate is not None)
        return candidate, checks

    fn = FunctionType(original.__code__, dict(original.__globals__, _first_improvement=trace),
                      original.__name__, original.__defaults__, original.__closure__)
    plan = fn(physical, mapping, GPUS, blocks, budget, tolerance)
    if len(bits) != plan.steps or sum(bits) != len(plan.swaps):
        raise ValueError('Unsupported step instrumentation')
    accepted = iter(plan.swaps)
    actions = [next(accepted) if ok else None for ok in bits]
    return plan, actions


def first_difference(left, right):
    """One-based first difference. A stopped planner adds no more swaps."""
    return next((i for i, (a, b) in enumerate(zip_longest(left, right), 1) if a != b), None)


def peaks(physical):
    return physical.reshape(len(physical), GPUS, -1).sum(axis=2, dtype=np.int64).max(axis=1)


def measure(planner, window, mapping, meta, tols, unbounded=False):
    number, logical, blocks, samples = window
    physical = np.take_along_axis(logical, mapping, axis=1)
    bound = termination_bound(physical, blocks)
    budget = bound if unbounded else BUDGET
    initial = peaks(physical)
    common = dict(meta, window=number, samples=samples, start_sha=sha(mapping.tobytes()),
                  budget=budget, termination_bound=bound, initial_peak_rows_sum=int(initial.sum()))
    results = {}
    for t in tols:
        plan, actions = traced_plan(planner, physical, mapping, blocks, budget, t)
        if unbounded and (plan.steps >= bound or plan.stop_reason == 'budget'):
            raise ValueError('Termination bound violated')
        final = peaks(np.take_along_axis(logical, plan.placement, axis=1))
        drop = initial - final
        if np.any(drop < 0) or np.any(drop % blocks) or (drop // blocks).sum() < len(plan.swaps):
            raise ValueError('Unexpected layer peak change')
        row = dict(common, tolerance=t, steps=plan.steps, checks=plan.checks,
                   pairs=len(plan.swaps), failed_steps=plan.steps-len(plan.swaps),
                   stop_reason=plan.stop_reason, residual_eligible=plan.residual_eligible,
                   final_peak_rows_sum=int(final.sum()), peak_rows_saved=int(drop.sum()),
                   peak_blocks_saved=int((drop // blocks).sum()),
                   plan_sha=sha(repr(plan.swaps).encode()), map_sha=sha(plan.placement.tobytes()))
        results[t] = row, plan, actions
    comparisons = []
    for a, b in combinations(tols, 2):
        ra, pa, aa = results[a]
        rb, pb, ab = results[b]
        step = first_difference(aa, ab)
        swap = first_difference(pa.swaps, pb.swaps)
        comparisons.append(dict(common, baseline=a, alternative=b,
            first_different_step=step, first_different_swap=swap,
            distinct_at_any_step=int(step is not None), distinct_final_plan=int(swap is not None),
            distinct_final_map=int(ra['map_sha'] != rb['map_sha']),
            steps_avoided=ra['steps']-rb['steps'], checks_avoided=ra['checks']-rb['checks'],
            pairs_avoided=ra['pairs']-rb['pairs'],
            peak_blocks_forgone=ra['peak_blocks_saved']-rb['peak_blocks_saved'],
            peak_rows_forgone=ra['peak_rows_saved']-rb['peak_rows_saved']))
    return results, comparisons


def replay(planner, maps, windows, reference):
    plans, comparisons = [], []
    for name, start in maps.items():
        current = start.copy()
        for i, window in enumerate(windows):
            def run(stage, mapping, tols=TOLS, unbounded=False):
                rows, diffs = measure(planner, window, mapping,
                    dict(stage=stage, mapping=name, ordinal=i+1), tols, unbounded)
                plans.extend(r[0] for r in rows.values())
                comparisons.extend(diffs)
                return rows

            base = run('cold_300', start)
            complete = run('cold_complete', start, unbounded=True)
            for t in TOLS:
                row, plan, actions = base[t]
                ref = reference[name, window[0], t]
                for field in ('plan_sha', 'map_sha', 'steps', 'checks', 'pairs', 'stop_reason'):
                    if str(row[field]) != ref[field]:
                        raise ValueError(f'Original screen mismatch: {name} window {window[0]} t{t} {field}')
                if complete[t][2][:BUDGET] != actions:
                    raise ValueError('Original bounded actions differ from complete prefix')
            if i < WARMUP:
                updated = run('warm_history', current, (1,))
            else:
                updated = run('warm_holdout', current)
            # Only this window's tolerance-one result enters the next window.
            current = updated[1][1].placement.copy()
    return plans, comparisons


def aggregate(rows, keys, measures):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    totals = []
    for key, group in groups.items():
        line = dict(zip(keys, key), windows=len(group))
        line.update({f'total_{k}': sum(r[k] for r in group) for k in measures})
        if 'first_different_step' in group[0]:
            gaps = [r['first_different_step'] for r in group if r['first_different_step'] is not None]
            line['earliest_step'] = min(gaps, default=None)
        totals.append(line)
    return totals


def audit(private, out, source):
    planner, hashes = load_planner(private)
    maps, windows = read_inputs(private)
    plans, comparisons = replay(planner, maps, windows, read_reference(source))
    totals = aggregate(plans, ('stage','mapping','tolerance'),
        ('steps','checks','pairs','failed_steps','initial_peak_rows_sum','final_peak_rows_sum',
         'peak_rows_saved','peak_blocks_saved'))
    pairs = aggregate(comparisons, ('stage','mapping','baseline','alternative'),
        ('distinct_at_any_step','distinct_final_plan','distinct_final_map',
         'steps_avoided','checks_avoided','pairs_avoided','peak_blocks_forgone','peak_rows_forgone'))
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (('plans',plans),('divergence',comparisons),('totals',totals),('pair-totals',pairs)):
        write(out/(name+'.csv'),rows)
    metadata = dict(screen_rows_verified=WINDOWS*len(MAP_FILES)*len(TOLS),
                    screen_sha256=sha(source.read_bytes()), runtime_sha256=hashes,
                    ordered_windows=[w[0] for w in windows], history_windows=WARMUP,
                    plan_rows=len(plans), comparison_rows=len(comparisons))
    (out/'summary.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (out/'provenance.md').write_text(
        'CPU-only counterfactual replay of all nonempty Book4096 screen windows. No service, GPU timing, '
        'weight movement or additional collection. Results measure modeled work and planner operations only. '
        'The three historical mappings reuse the same windows and are not independent replications.\n\n'
        'cold_300 reproduces every original plan and map digest. cold_complete starts each window afresh '
        'with the same historical placement. A successful step removes at least one full block from one layer peak. '
        'Each layer has at most one unsuccessful step before removal. The guaranteed budget is the sum of '
        'whole headroom blocks at the start plus the number of layers plus one. The bounded action sequence '
        'must be the first 300 steps of this replay, or the entire sequence if it terminates earlier.\n\n'
        'For each starting map, warm_history uses only tolerance 1 on the first eight windows. Each of the '
        'last four warm_holdout windows starts all tolerances from the same placement obtained from prior '
        'windows. Only tolerance 1 updates the next start. Every rolling search is limited to 300 steps. '
        'No selection on the holdout. Recorded routing is fixed and each window is evaluated on its own loads. '
        'This is neither a next-window prediction nor an online speedup measurement.\n\n'
        'The sum of the per-layer GPU peaks is measured in padded rows. Peak reductions in blocks use each '
        'layer’s actual alignment. Steps include unsuccessful searches. first_different_step counts search '
        'steps from 1, including failures, and detects the first different cumulative plan at equal budgets. '
        'first_different_swap counts accepted exchanges only. Blanks indicate no divergence. All ties retained. '
        'Avoided operations and forgone peak reductions equal baseline minus alternative.\n')
    print(json.dumps(metadata), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--screen-csv', type=Path)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.dont_write_bytecode = True
    files = [root/SCREEN/'windows.csv' for root in
             (args.private/'reports', Path(__file__).resolve().parent/'results')]
    source = args.screen_csv or next((p for p in files if p.is_file()), None)
    if not source:
        parser.error('Use --screen-csv to supply the original verified windows.csv')
    audit(args.private, args.out, source)


if __name__ == '__main__':
    main()
