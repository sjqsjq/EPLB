"""Matched completion-order timing for native, collect-only and two actual Flash migration arms."""
import argparse
import bisect
from pathlib import Path

import client
from model_commit_progress import actual_requests,commit_bounds
from model_flash_long_window import capacity
from model_formal_arm_report import write_csv


def report(root,out):
    private=(root/'private').resolve()
    paths={'identity':private/'v41flash-fixed-cohort-13/prover-identity',
           'collect_layout':private/'v41flash-fixed-formal-13-prover-collect-layout-01/collect',
           'aero13':private/'v41flash-fixed-cohort-13/prover-aero',
           'aero20':private/'v41flash-fixed-cohort-20/prover-aero'}
    obs={name:actual_requests(p) for name,p in paths.items()}
    if any(o is None for o in obs.values()):raise ValueError('Complete paired client records required')
    native=obs['identity'];pool=capacity(paths['identity'],'identity')
    if any(o[0]['workload_sha256']!=native[0]['workload_sha256'] or client.agreement(o[1],native[1])!=1 for o in obs.values()):
        raise ValueError('Actual output or workload mismatch')
    if pool is None or any(capacity(p,'aero' if name!='identity' else 'identity')!=pool for name,p in paths.items()):
        raise ValueError('Actual DSV4 pool mismatch')
    commits={name:commit_bounds(paths[name]/'server.log',obs[name][3]) for name in ('aero13','aero20')}
    for name,events in commits.items():
        if not events or events[0][3] is None:raise ValueError('Actual first publication timestamp missing')
    rows=[];bound=[]
    for name,events in commits.items():
        t=obs[name][2];first=events[0]
        bound.append(dict(arm=name,first_commit_lower_s=first[3],first_commit_upper_s=first[4],
                          completions_definitely_before=bisect.bisect_left(t,first[3]),
                          completions_at_or_before_upper=bisect.bisect_right(t,first[4]),actual_first_pairs=first[1]))
    before_end=min(bisect.bisect_left(obs[name][2],events[0][3]) for name,events in commits.items())-1
    after=max(bisect.bisect_right(obs[name][2],max(0,events[0][4])) for name,events in commits.items())
    intervals=[]
    if before_end>0:intervals.append(('before_both_first_publications',0,before_end))
    for first in range(after,4095,512):intervals.append(('after_both_first_publications',first,min(first+512,4095)))
    for stage,first,last in intervals:
        elapsed={name:o[2][last]-o[2][first] for name,o in obs.items()}
        if min(elapsed.values())<=0:raise ValueError('Nonpositive completion interval')
        for name,duration in elapsed.items():
            rows.append(dict(stage=stage,first_completion_ordinal=first+1,last_completion_ordinal=last+1,
                  completed_between_ordinals=last-first,arm=name,elapsed_s=duration,requests_per_s=(last-first)/duration,
                  pct_vs_native=100*(elapsed['identity']/duration-1),pct_vs_aero13=100*(elapsed['aero13']/duration-1)))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'first-commit-bounds.csv',bound);write_csv(out/'completion-intervals.csv',rows)
    write_csv(out/'whole-services.csv',[dict(arm=name,requests_per_s=o[0]['requests_per_s'],duration_s=o[0]['duration_s'],
                  mean_ttft_ms=o[0]['mean_ttft_ms'],exact_to_identity=4096) for name,o in obs.items()])
    (out/'provenance.md').write_text('Four actual same-pool C128 frozen Prover arms with exact ordered outputs. '
         'The pre-publication interval ends before both AERO first all-rank commit lower bounds; after-publication '
         'intervals begin strictly after both upper bounds and use identical completion ordinals for all four arms. '
         'Native Identity and collect-only have no online publication. This is an observed completion-order comparison, '
         'not a causal isolated kernel-time decomposition.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root,a.out)
