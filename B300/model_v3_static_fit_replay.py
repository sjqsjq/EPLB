"""Independent fit-only V3 one-copy static placement proxy, using actual calibration counts."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from model_flash_static_step_audit import per_forward
from model_formal_arm_report import write_csv
from model_replay_costs import FIT, actual_counts
from models import MODELS
from replay_routes import build_swap_plan
import run


def report(root, out):
    private = (root / 'private').resolve()
    capture = private / 'v3-independent-calibration-01/prover'
    counts, identity, active, _ = actual_counts(capture, 'v3')
    spec = MODELS['v3']
    if identity.shape != (58, 256) or not np.array_equal(identity, np.tile(np.arange(256), (58, 1))):
        raise ValueError('Expected actual one-copy native V3 calibration')
    if len(active) != 58 or len(counts) != 33 or spec.dense_layers != 3:
        raise ValueError('Unexpected calibration geometry or chronological split')
    # Normal DeepEP with JIT DeepGEMM uses alignment128 in the V310 runtime.
    fit_work = ((counts[:FIT].sum(axis=1) + 127) // 128 * 128).sum(axis=0)
    plan = build_swap_plan(fit_work, identity, 8, 128, 300)
    frozen = plan.placement
    if not np.array_equal(np.sort(frozen, axis=1), identity):
        raise ValueError('Proposed placement must preserve one copy of each logical expert')
    base, proposed = per_forward(counts, identity), per_forward(counts, frozen)
    cross = frozen // 32 != identity // 32
    rows = []
    for partition, start, end in [('fit', 0, FIT), ('holdout', FIT, len(counts))]:
        for metric, old_values in base.items():
            old, new = old_values[start:end], proposed[metric][start:end]
            rows.append(dict(partition=partition, metric=metric, forwards=end-start,
                identity_sum=int(old.sum()), frozen_sum=int(new.sum()),
                change_pct=100*(new.sum()/old.sum()-1), layer_forward_cells=int(old.size),
                cells_improved=int((new<old).sum()), cells_unchanged=int((new==old).sum()),
                cells_worsened=int((new>old).sum()), actual_migration=False))
    # Physical layer IDs include the three dense layers, which remain untouched.
    full_map = np.concatenate((np.tile(np.arange(256), (3, 1)), frozen), axis=0)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/'summary.csv', rows)
    run.write(out/'proof.json', dict(model='v3', domain='prover', actual_forward_count=len(counts),
        fit_calls=FIT, holdout_calls=len(counts)-FIT, actual_routed_layers=58, actual_physical_layers=61,
        alignment_proxy=128, planner_budget=300, simulated_steps=plan.steps, simulated_pairs=len(plan.swaps),
        simulated_cross_rank_slots=int(cross.sum()), simulated_cross_rank_layers=int(cross.any(axis=1).sum()),
        proposed_physical_map_sha256=hashlib.sha256(full_map.astype('<i4').tobytes()).hexdigest(),
        actual_migration=False))
    (out/'provenance.md').write_text('CPU-only independent V3 calibration Prover, actual all-eight-origin 33 forward captures, '
        'fit first sixteen only and score the last seventeen after freezing a one-copy layout. The V310 isolated runtime '
        'normal_expert_alignment selects 128 with JIT DeepGEMM enabled; align globally summed expert rows per forward '
        'before the fit planner, with a fixed budget of 300. Each metric takes the rank peak within each actual forward '
        'and routed layer before summing. Dense offset three is applied exactly once for the proposed physical map digest. '
        'Remote counts represent routed assignments, without deduplicated DeepEP payload or timing. No real service, '
        'expert migration, or output-equivalence claim follows from this replay.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report(args.root, args.out)
