"""Compare late-layer restricted native migration candidates using actual calibration routes."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from model_replay_costs import FIT, actual_counts, metrics
from model_native_budget_flash import BUDGET, LAYERS
from models import MODELS
from replay_routes import build_swap_plan, compute_headroom


def report(root, out):
    private = (root / 'private').resolve()
    rows = []
    for mid in ('v3', 'glm53'):
        model = MODELS[mid]
        for domain in ('prover', 'book'):
            counts, placement, active, _ = actual_counts(
                private / f'{mid}-independent-calibration-01' / domain, mid)
            fit = counts[:FIT].sum(axis=0)
            holdout = counts[FIT:].sum(axis=0)
            work = np.take_along_axis(fit.sum(axis=0), placement, axis=1)
            for fraction in (1, .5, .25):
                floor = model.layers - math.ceil(model.moe_layers * fraction)
                allowed = active[active + model.dense_layers >= floor]
                stats = compute_headroom(work[allowed], 8, 1)
                eligible = [i for i, ok in enumerate(stats.eligible) if ok]
                chosen = allowed[np.array(sorted(eligible, key=lambda i: (-stats.delta[i], int(allowed[i])))[:LAYERS], dtype=np.int64)]
                masked = np.zeros_like(work)
                masked[chosen] = work[chosen]
                plan = build_swap_plan(masked, placement, 8, 1, BUDGET)
                for partition, actual in (('fit', fit), ('holdout', holdout)):
                    peak, worst, remote, total = metrics(actual, placement)
                    new_peak, new_worst, new_remote, _ = metrics(actual, plan.placement)
                    rows.append(dict(model=mid, domain=domain, partition=partition, tail_fraction=fraction,
                                     physical_layer_floor=floor, selected_layers=' '.join(str(int(x)+model.dense_layers) for x in chosen),
                                     planned_pairs=len(plan.swaps), changed_layers=int(np.count_nonzero(np.any(placement != plan.placement,axis=1))),
                                     original_peak=peak, simulated_peak=new_peak, peak_reduction_pct=100*(1-new_peak/peak),
                                     original_worst_ratio=worst, simulated_worst_ratio=new_worst,
                                     simulated_remote_delta=new_remote-remote, routed_assignments=total, actual_migration=False))
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'replay.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out / 'provenance.md').write_text(
        'Actual independent V3/GLM native calibration, first 16 fit forwards and same 17 '
        'chronological holdout forwards. Fit-selected high-headroom eight-layer cap and '
        '32-step planner are unchanged; candidate scope is all routed layers, last half '
        'or last quarter of model layers. The late-layer restriction is motivated by real '
        'matched-cohort activation differences at earlier migrated layers and tests a '
        'hypothesis about numerical propagation, not a correctness guarantee. Raw token '
        'peak and remote assignments are proxies; no online migration or service timing.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report(args.root, args.out)
