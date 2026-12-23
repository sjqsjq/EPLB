"""Fit a shared expert-layer candidate pool from independent two-domain calibration."""
import argparse
from pathlib import Path

import numpy as np

import run
from model_formal_arm_report import write_csv
from model_replay_costs import FIT,actual_counts,metrics
from replay_routes import build_swap_plan,compute_headroom
from models import MODELS


def report(root,out):
    private=(root/'private').resolve()
    rows=[]
    pools=[]
    for mid in ('v3','glm53','v41flash'):
        model=MODELS[mid]
        captures={}
        for domain in ('prover','book'):
            counts,placement,active,_=actual_counts(private/f'{mid}-independent-calibration-01'/domain,mid)
            fit=counts[:FIT].sum(axis=0)
            holdout=counts[FIT:].sum(axis=0)
            work=np.take_along_axis(fit.sum(axis=0),placement,axis=1)
            stats=compute_headroom(work[active],8,1)
            scores=np.where(stats.eligible,stats.delta,0)
            captures[domain]=(fit,holdout,placement,active,work,scores,len(counts)-FIT)
        a,b=captures.values()
        if not np.array_equal(a[2],b[2]) or not np.array_equal(a[3],b[3]):
            raise ValueError('Native calibration placement or active layer set differs')
        active=a[3]
        # Each fit capture contains the same fixed number of actual forwards.
        shared_scores=a[5]+b[5]
        shared_order=sorted(range(len(active)),key=lambda i:(-shared_scores[i],int(active[i])))
        for cap in (4,8,12):
            selected=active[np.array(shared_order[:cap])]
            pools.append(dict(model=mid,persistent_layer_cap=cap,
                         physical_layer_ids=sorted(int(i)+model.dense_layers for i in selected),
                         fit_domains=['prover','book'],fit_forwards_per_domain=FIT,
                         pooled_fit_headroom=float(sum(shared_scores[i] for i in shared_order[:cap]))))
            for domain,(fit,holdout,placement,active,work,scores,holdout_forwards) in captures.items():
                order=sorted(range(len(active)),key=lambda i:(-scores[i],int(active[i])))
                dynamic=active[np.array(order[:cap])]
                for label,allowed in (('shared_persistent_pool',selected),('domain_fit_top_layers',dynamic)):
                    masked=np.zeros_like(work)
                    masked[allowed]=work[allowed]
                    plan=build_swap_plan(masked,placement,8,1,32)
                    for partition,counts,forwards in (('fit',fit,FIT),('holdout',holdout,holdout_forwards)):
                        peak,worst,remote,_=metrics(counts,placement)
                        after,after_worst,after_remote,_=metrics(counts,plan.placement)
                        rows.append(dict(model=mid,domain=domain,partition=partition,forwards=forwards,
                                         cap=cap,selection=label,physical_layer_ids=' '.join(str(int(i)+model.dense_layers) for i in sorted(allowed)),
                                         planned_pairs=len(plan.swaps),candidate_checks=plan.checks,
                                         original_peak=peak,simulated_peak=after,peak_reduction_pct=100*(1-after/peak),
                                         original_worst_ratio=worst,simulated_worst_ratio=after_worst,
                                         simulated_remote_delta=after_remote-remote,actual_migration=False))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'replay.csv',rows)
    run.write(out/'pools.json',dict(pools=pools))
    (out/'provenance.md').write_text('CPU-only actual independent native calibration replay, first 16 fit forwards '
        'per domain, 17 chronological holdout forwards. Fixed candidate pools are selected by summed per-domain '
        'recoverable peak headroom on fit captures; holdout is unused for layer selection or plan. Compare '
        'a single persistent shared pool of four/eight/twelve layers against per-domain fit top layers at '
        'the same 32-step planner budget. The persistent pool bounds how many original-rank sparse paths can '
        'ever become active during a run. Raw token peak/remote counts are planning proxies; actual serving '
        'correctness, live migration and throughput remain unmeasured by this replay.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    report(args.root,args.out)
