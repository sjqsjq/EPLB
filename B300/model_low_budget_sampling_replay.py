"""Sensitivity of bounded layer-capped plans to lower-rate actual calibration sampling."""
import argparse
import csv
from pathlib import Path

import numpy as np

from model_replay_costs import FIT, actual_counts, metrics
from model_native_budget_flash import BUDGET, LAYERS
from replay_routes import build_swap_plan, compute_headroom


def report(root, out):
    private = (root / 'private').resolve()
    rows = []
    for mid in ('v41flash', 'v3', 'glm53'):
        for domain in ('prover', 'book'):
            counts, placement, active, _ = actual_counts(
                private / f'{mid}-independent-calibration-01' / domain, mid)
            holdout = counts[FIT:].sum(axis=0)
            peak, worst, remote, total = metrics(holdout, placement)
            full_plan = None
            settings = [('fixed', stride, offset) for stride in (1, 2, 4) for offset in range(stride)]
            settings += [('rotating', stride, phase) for stride in (2, 4) for phase in range(stride * stride)]
            for scheme, stride, offset in settings:
                if scheme == 'fixed':
                    sample = counts[offset:FIT:stride]
                else:
                    positions = np.arange(FIT) + offset
                    group, position = np.divmod(positions, stride)
                    sample = counts[:FIT][position == group % stride]
                work = np.take_along_axis(sample.sum(axis=(0, 1)), placement, axis=1)
                stats = compute_headroom(work[active], 8, 1)
                eligible = [i for i, ok in enumerate(stats.eligible) if ok]
                chosen = active[np.array(sorted(eligible, key=lambda i: (-stats.delta[i], i))[:LAYERS], dtype=np.int64)]
                masked = np.zeros_like(work)
                masked[chosen] = work[chosen]
                plan = build_swap_plan(masked, placement, 8, 1, BUDGET)
                if stride == 1:
                    full_plan = plan.placement.copy()
                new_peak, new_worst, new_remote, _ = metrics(holdout, plan.placement)
                rows.append(dict(model=mid, domain=domain, fit_forwards=FIT,
                                 actual_sampled_forwards=len(sample), scheme=scheme, stride=stride, offset=offset,
                                 holdout_forwards=len(counts)-FIT, planned_pairs=len(plan.swaps),
                                 changed_layers=int(np.count_nonzero(np.any(placement != plan.placement, axis=1))),
                                 placement_slots_different_from_full=int(np.count_nonzero(plan.placement != full_plan)),
                                 original_holdout_peak=peak, simulated_holdout_peak=new_peak,
                                 holdout_peak_reduction_pct=100*(1-new_peak/peak),
                                 original_holdout_worst_ratio=worst, simulated_holdout_worst_ratio=new_worst,
                                 simulated_holdout_remote_delta=new_remote-remote, total_holdout_assignments=total,
                                 actual_migration=False))
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'replay.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out / 'provenance.md').write_text(
        'CPU sensitivity using the same actual independent six native calibration captures. '
        'Each fit window has 16 global forwards. Every deterministic phase of strides 1, 2 and 4 '
        'is evaluated without choosing a phase from the next 17 holdout forwards. The live rotating selector is also simulated over all stride-squared phase offsets, using the observed prefill-only sequence (decode/interleaved forwards are absent). The planner '
        'uses a budget of 32 steps and up to eight fit-selected high-headroom layers. '
        'The input is the original raw token-count proxy, not runtime padded counts. '
        'The holdout counts are unchanged across settings. No actual migration or service timing '
        'is produced, and a sampling setting with similar proxy quality may still change live '
        'controller state, numerical outputs, transaction counts, and communication costs.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report(args.root, args.out)
