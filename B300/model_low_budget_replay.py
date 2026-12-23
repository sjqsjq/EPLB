"""Compare fixed swap budgets and fit-selected layer caps on actual calibration routes."""
import argparse
import csv
from pathlib import Path

import numpy as np

from model_replay_costs import FIT, actual_counts, metrics, payload_sizes
from models import MODELS
from replay_routes import build_swap_plan, compute_headroom


BUDGETS = (16, 32, 64, 100, 300)
LAYER_CAPS = (4, 8, 0)


def report(root, out):
    private = (root / 'private').resolve()
    rows = []
    for mid in ('v41flash', 'v3', 'glm53'):
        folder = private / f'{mid}-independent-calibration-01'
        sizes = payload_sizes((root / 'models' / mid).resolve())
        for domain in ('prover', 'book'):
            counts, placement, active, _ = actual_counts(folder / domain, mid)
            fit = counts[:FIT].sum(axis=0)
            holdout = counts[FIT:].sum(axis=0)
            work = np.take_along_axis(fit.sum(axis=0), placement, axis=1)
            stats = compute_headroom(work[active], 8, 1)
            # Select layers using only recoverable peak work in the fit window.
            # The measured holdout is never used to choose a layer or a swap.
            order = sorted(range(len(active)),
                           key=lambda i: (-stats.delta[i], int(active[i])))
            for cap in LAYER_CAPS:
                selected = active[np.array(sorted(order[:cap] if cap else order))]
                for budget in BUDGETS:
                    plan = build_swap_plan(work[selected], placement[selected], 8, 1, budget)
                    proposed = placement.copy()
                    proposed[selected] = plan.placement
                    changed = np.count_nonzero(np.any(placement != proposed, axis=1))
                    payload = 0
                    missing = 0
                    for swap in plan.swaps:
                        layer = int(selected[swap.layer_id]) + MODELS[mid].dense_layers
                        for expert in (swap.logical_a, swap.logical_b):
                            size = sizes.get((layer, expert))
                            if size is None:
                                missing += 1
                            else:
                                payload += size
                    for partition, actual, forwards in (
                        ('fit', fit, FIT), ('holdout', holdout, len(counts) - FIT)
                    ):
                        peak, worst, remote, total = metrics(actual, placement)
                        new_peak, new_worst, new_remote, _ = metrics(actual, proposed)
                        rows.append(dict(
                            model=mid, domain=domain, partition=partition, forwards=forwards,
                            layer_cap=cap if cap else 'all', selected_layers=len(selected),
                            selected_layer_ids=" ".join(str(int(i)+MODELS[mid].dense_layers) for i in selected),
                            final_changed_layers=int(changed), search_budget=budget,
                            search_steps=plan.steps, candidate_checks=plan.checks,
                            planned_pairs=len(plan.swaps), original_token_peak_sum=peak,
                            simulated_token_peak_sum=new_peak,
                            peak_reduction_pct=100 * (1 - new_peak / peak),
                            original_worst_ratio=worst, simulated_worst_ratio=new_worst,
                            total_routed_assignments=total, remote_delta=new_remote - remote,
                            checkpoint_payload_bytes=payload if not missing else '',
                            actual_migration=False))
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'replay.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out / 'provenance.md').write_text(
        'CPU-only planning sensitivity on the existing independent actual native calibration '
        'capture, three models and both domains. Each capture has 16 fit and 17 chronological '
        'holdout global forwards, and the stored per-origin counts are independently revalidated '
        'against all eight rank dumps. Candidate layer caps are four, eight, or all eligible '
        'layers, selected by fit-window recoverable peak headroom with deterministic layer-index '
        'ties. Budgets 16/32/64/100/300 are planner search steps, not guaranteed swap counts. '
        'The simulated plan is frozen for evaluation on fit and holdout. Raw token counts are '
        'a proxy; the online padded planner and real transport have additional costs. '
        'Payload bytes use actual checkpoint headers. No new GPU execution, live expert migration, '
        'or end-to-end throughput is inferred.\n'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report(args.root, args.out)
