"""Compare production tolerance plans from common 94-layer starting layouts."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from qwen_near_evolving import (MIN_SWAPS, RANKS, PaperScheduler, build_swap_plan,
                                compute_headroom, csv_write, digest, paper_planner, windows)

BUDGET = 300


def peak_sum(logical, placement):
    physical = np.take_along_axis(logical, placement, axis=1)
    return int(physical.reshape(physical.shape[0], RANKS, -1).sum(axis=2).max(axis=1).sum())


def plan_at(padded, placement, blocks, tolerance):
    work = np.take_along_axis(padded, placement, axis=1)
    plan = build_swap_plan(work, placement, RANKS, blocks, BUDGET, tolerance)
    accepted = len(plan.swaps) >= MIN_SWAPS
    return plan, plan.placement.copy() if accepted else placement.copy(), accepted


def common_rows(mode, setting, record, next_record, placement, origins):
    idx, raw, padded, blocks, samples = record
    before = peak_sum(padded, placement)
    next_before = peak_sum(next_record[2], placement) if next_record else None
    rows = []
    for tolerance in range(3):
        plan, after, accepted = plan_at(padded, placement, blocks, tolerance)
        current_after = peak_sum(padded, after)
        next_after = peak_sum(next_record[2], after) if next_record else None
        rows.append(dict(mode=mode, length=setting[0], concurrency=setting[1], window=idx,
                         samples=samples, layers=padded.shape[0], budget=BUDGET,
                         origin_tolerances=','.join(map(str, origins)), start_layout_sha256=digest(placement),
                         tolerance=tolerance, steps=plan.steps, checks=plan.checks, planned_swaps=len(plan.swaps),
                         accepted=accepted, accepted_swaps=len(plan.swaps) if accepted else 0,
                         stop_reason=plan.stop_reason, accepted_layout_sha256=digest(after),
                         current_peak_sum_before=before, current_peak_sum_after=current_after,
                         current_peak_reduction=before-current_after,
                         next_window=next_record[0] if next_record else None,
                         next_peak_sum_before=next_before, next_peak_sum_after=next_after,
                         next_peak_reduction=next_before-next_after if next_record else None))
    for row in rows:
        row['steps_saved_vs_0'] = rows[0]['steps']-row['steps']
        row['checks_saved_vs_0'] = rows[0]['checks']-row['checks']
        row['current_peak_excess_vs_0'] = row['current_peak_sum_after']-rows[0]['current_peak_sum_after']
        row['next_peak_excess_vs_0'] = row['next_peak_sum_after']-rows[0]['next_peak_sum_after'] if next_record else None
    return rows


def compare_replay(setting, records, mode, old):
    identity = np.tile(np.arange(records[0][1].shape[1]), (records[0][1].shape[0], 1))
    schedulers = [PaperScheduler(RANKS, 16, 8) for _ in range(3)]
    start = identity
    if mode == 'prebalanced':
        _, raw, padded, blocks, samples = records[0]
        stat = compute_headroom(padded, RANKS, blocks, 1)
        for scheduler in schedulers:
            scheduler.evaluate(raw, stat.normalized, samples, False)
        _, start, _ = plan_at(padded, identity, blocks, 1)
        records = records[1:]
    placements = [start.copy() for _ in range(3)]
    rows = []
    for index, record in enumerate(records):
        idx, raw, padded, blocks, samples = record
        next_record = records[index+1] if index+1 < len(records) else None
        groups = {}
        for tolerance in range(3):
            prior = placements[tolerance]
            item = old[mode, *setting, idx, tolerance]
            stat = compute_headroom(np.take_along_axis(padded, prior, axis=1), RANKS, blocks, tolerance)
            decision = schedulers[tolerance].evaluate(raw, stat.normalized, samples, False)
            if digest(prior) != item['prior_layout_sha256'] or decision.should_plan != (item['should_plan']=='True') or decision.state != item['policy_state']:
                raise ValueError('Original evolving start or policy differs')
            if decision.should_plan:
                plan, after, accepted = plan_at(padded, prior, blocks, tolerance)
                if plan.steps != int(item['steps']) or len(plan.swaps) != int(item['planned_swaps']) or accepted != (item['accepted']=='True'):
                    raise ValueError('Original evolving plan differs')
                if hashlib.sha256(repr(plan.swaps).encode()).hexdigest() != item['ordered_plan_sha256']:
                    raise ValueError('Original ordered plan differs')
                if stat.eligible.any():
                    key = digest(prior)
                    if key not in groups:
                        groups[key] = (prior.copy(), [])
                    groups[key][1].append(tolerance)
                placements[tolerance] = after
            if digest(placements[tolerance]) != item['accepted_layout_sha256']:
                raise ValueError('Original accepted mapping differs')
        for placement, origins in groups.values():
            rows.extend(common_rows(mode, setting, record, next_record, placement, origins))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['mode'], row['length'], row['concurrency'], row['tolerance']].append(row)
    result = []
    for (mode,length,concurrency,tolerance), data in sorted(groups.items()):
        next_rows = [r for r in data if r['next_window'] is not None]
        item = dict(mode=mode,length=length,concurrency=concurrency,tolerance=tolerance,
                    common_starts=len(data), next_windows=len(next_rows), next_missing=len(data)-len(next_rows))
        for key in ('steps','checks','planned_swaps','accepted_swaps','steps_saved_vs_0','checks_saved_vs_0',
                    'current_peak_sum_before','current_peak_sum_after','current_peak_reduction','current_peak_excess_vs_0'):
            item[key] = sum(r[key] for r in data)
        for key in ('next_peak_sum_before','next_peak_sum_after','next_peak_reduction','next_peak_excess_vs_0'):
            item[key] = sum(r[key] for r in next_rows) if next_rows else None
        for prefix, group in (('current',data),('next',next_rows)):
            key = prefix+'_peak_excess_vs_0'
            for label, sign in (('worse',1),('better',-1),('equal',0)):
                item[prefix+'_'+label+'_vs_0'] = sum(int(np.sign(r[key]))==sign for r in group)
        result.append(item)
    return result


def main(capture, previous, out):
    with (previous / 'windows.csv').open() as fp:
        old = {(r['mode'],int(r['length']),int(r['concurrency']),int(r['window']),int(r['tolerance'])):r
               for r in csv.DictReader(fp) if r['budget']=='300'}
    with (capture / 'screen.csv').open() as fp:
        screen = {(int(r['window']),int(r['threshold'])):r for r in csv.DictReader(fp)}
    rows=[]
    for setting, records in windows(capture).items():
        for index, record in enumerate(records):
            idx, raw, padded, blocks, samples = record
            if padded.shape[0] != 94:
                raise ValueError('Expected all 94 layers')
            identity = np.tile(np.arange(padded.shape[1]), (padded.shape[0], 1))
            next_record = records[index+1] if index+1<len(records) else None
            for tolerance in range(3):
                plan, _, _ = plan_at(padded,identity,blocks,tolerance)
                original = screen[idx,tolerance]
                if (plan.steps != int(original['steps']) or len(plan.swaps) != int(original['pairs']) or
                        digest(plan.placement) != original['layout_sha256'] or
                        hashlib.sha256(repr(plan.swaps).encode()).hexdigest() != original['plan_sha256']):
                    raise ValueError('Original cold screen differs')
            rows.extend(common_rows('cold_screen',setting,record,next_record,identity,[0,1,2]))
        for mode in ('evolving','prebalanced'):
            rows.extend(compare_replay(setting,records,mode,old))
    out.mkdir(parents=True,exist_ok=False)
    csv_write(out / 'windows.csv', rows)
    csv_write(out / 'summary.csv', summarize(rows))
    source=hashlib.sha256(Path(paper_planner.__file__).read_bytes()).hexdigest()
    (out / 'provenance.md').write_text(
        '# Actual captured full-layer shared-budget counterfactual\n\n'
        'All 78 existing Identity-layout captures are verified against the prior cold screen; no new GPU data. '
        'The evolving and prebalanced trajectories reproduce the previous policy decisions, ordered plan hashes and accepted map hashes at budget 300. '
        'Each distinct starting map at a window where at least one trajectory actually triggered an eligible search is evaluated at tolerances 0/1/2. '
        'Origin tolerances record which prior trajectories triggered that common start. Duplicate starts within a mode/window are counted once. '
        'The cold screen is a separate 78-window unconditional search comparison. Each tolerance applies its plan only when at least eight pairs are available. '
        'Peak sums are the sum over all 94 layers of the maximum padded work on any of the eight ranks, in padded rows. '
        'Current and next-window work use the same fixed logical captured input for all maps; next means the immediately following retained window within the same setting. '
        'The final retained window has no next observation and is blank. Signed differences are retained; negative excess means fewer padded rows than tolerance 0. '
        'Results are fixed-sample CPU counterfactuals and do not predict online throughput, migration overlap or execution time. '
        'No raw expert counters or requests are exported. Production planner SHA256 '+source+'.\n')
    print('Common starts',len(rows)//3,'rows',len(rows))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture',type=Path)
    parser.add_argument('previous',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    main(args.capture,args.previous,args.out)
