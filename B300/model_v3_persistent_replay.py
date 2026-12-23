"""300-step replay of independently frozen V3 physical candidate layers."""
import argparse
from pathlib import Path

import numpy as np

import run
from model_formal_arm_report import write_csv
from model_replay_costs import FIT, actual_counts, metrics
from models import MODELS
from replay_routes import build_swap_plan


def report(root, proof, out):
    spec=MODELS['v3']
    candidate=next(p for p in run.read(proof)['pools'] if p['model']=='v3' and p['persistent_layer_cap']==8)
    physical=tuple(candidate['physical_layer_ids'])
    compact=np.array(physical)-spec.dense_layers
    if spec.dense_layers!=3 or spec.layers!=61 or tuple(physical)!=(13,16,21,24,26,28,45,47):
        raise ValueError('Unexpected independent V3 physical layer pool or dense offset')
    rows=[]
    for domain in ('prover','book'):
        folder=(root/'private').resolve()/'v3-independent-calibration-01'/domain
        counts,placement,active,_=actual_counts(folder,'v3')
        if not set(compact).issubset(active):
            raise ValueError('Physical pool maps outside actual routed calibration layers')
        fit=counts[:FIT].sum(axis=0)
        holdout=counts[FIT:].sum(axis=0)
        work=np.take_along_axis(fit.sum(axis=0),placement,axis=1)
        for setting,allowed in (('full_routed',active),('persistent_eight',compact)):
            selected=np.zeros_like(work)
            selected[allowed]=work[allowed]
            plan=build_swap_plan(selected,placement,8,1,300)
            changed=sorted({int(s.layer_id)+spec.dense_layers for s in plan.swaps})
            if setting=='persistent_eight' and not set(changed).issubset(physical):
                raise ValueError('Replay planner escaped independent frozen pool')
            for label,profile in (('fit',fit),('holdout',holdout)):
                before,worst,remote,_=metrics(profile,placement)
                after,after_worst,after_remote,_=metrics(profile,plan.placement)
                rows.append(dict(domain=domain,partition=label,policy=setting,budget=300,
                      physical_candidate_layers=' '.join(str(int(i)+spec.dense_layers) for i in allowed),
                      actual_fit_forwards=FIT,actual_holdout_forwards=len(counts)-FIT,
                      simulated_steps=plan.steps,simulated_pairs=len(plan.swaps),candidate_checks=plan.checks,
                      simulated_changed_physical_layers=' '.join(map(str,changed)),
                      peak_reduction_proxy_pct=100*(1-after/before),before_worst_ratio=worst,
                      simulated_worst_ratio=after_worst,simulated_remote_delta=after_remote-remote,actual_migration=False))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'replay.csv',rows)
    run.write(out/'proof.json',dict(physical_layer_ids=list(physical),compact_layer_indices=compact.tolist(),
              dense_offset=spec.dense_layers,actual_model_layers=spec.layers,budget=300,
              frozen_pool_proof_sha256=run.sha(proof)))
    (out/'provenance.md').write_text('CPU-only 300-step token-proxy planning on actual independent eight-origin '
        'native calibration, same fit16/holdout17 split and old independently frozen physical IDs. The '
        'raw recorder includes three dense layers; calibration removes them exactly once, and compact indices '
        'are converted back to physical IDs exactly once. Live V3 planner rows use full physical layer indices. '
        'No real migration or service timing occurs in this replay.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--proof',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    report(args.root,args.proof,args.out)
