"""Align the second actual Book commit with measured kth completion trajectories."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from qwen_prover_book_report import check, export, run, save, timings
from qwen_route_baseline_crossings import crossing

ARMS=('sampling-control','quiet1','recover16')


def report(private,results,out):
    arms={};ref=None
    for arm in ARMS:
        folder=private/f'q235-prover-book-256-sampling-{arm.removeprefix("sampling-")}'
        path=folder/'runs/prefill-prover_book-01-aero';record=export.read_run(path/'done.json');e=timings(path,record[0]);manifest=run.read(folder/'manifest.json')
        if ref is None:ref=(manifest,record,e)
        else:
            m,r,ev=ref
            check(manifest['config']==m['config'] and record[1]==r[1] and [x[3] for x in ev]==[x[3] for x in e],'Inconsistent source or ordered outputs')
        arms[arm]=(sorted(x[1] for x in e[4096:]),min(x[0] for x in e[4096:]))
    all_commits=list(csv.DictReader((results/'q235-route-sampling-256-01/commit_timing.csv').open()))
    second={arm:[r for r in all_commits if r['arm']==arm and r['phase']=='Book'][1] for arm in ARMS}
    bounds={a:(int(x['book_completed_low']),int(x['book_completed_high'])) for a,x in second.items()}
    def position(arm,k):
        lo,hi=bounds[arm]
        return 'before' if k<=lo else 'after' if k>hi else 'uncertain'
    base=ARMS[0];rows=[];summaries=[];crossings=[]
    for other in ARMS[1:]:
        for scope in ('book_local_origin','book_client_origin'):
            a,b=arms[base][0],arms[other][0]
            if scope=='book_local_origin':a=[x-arms[base][1] for x in a];b=[x-arms[other][1] for x in b]
            crossings.append(dict(arm=base,baseline=other,scope=scope,**crossing(a,b)))
            groups=defaultdict(list)
            for k,(x,y) in enumerate(zip(a,b),1):
                first,second_status=position(base,k),position(other,k);lead=1000*(y-x)
                rows.append(dict(baseline=other,scope=scope,k=k,default_completion_s=x,ablation_completion_s=y,
                                 default_lead_ms=lead,default_second_commit=first,ablation_second_commit=second_status))
                groups[first,second_status].append((k,lead))
            for (first,second_status),values in groups.items():
                worst=min(values,key=lambda v:v[1]);best=max(values,key=lambda v:v[1])
                summaries.append(dict(baseline=other,scope=scope,default_second_commit=first,ablation_second_commit=second_status,
                                      positions=len(values),default_earlier=sum(v>0 for _,v in values),min_lead_ms=worst[1],min_lead_k=worst[0],max_lead_ms=best[1],max_lead_k=best[0]))
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (('second_commit.csv',list(second.values())),('completion_comparison.csv',rows),('summary.csv',summaries),('crossings.csv',crossings)):
        save(out/name,list(table[0]),table)
    (out/'provenance.md').write_text('Actual C256 same-overlay sampling/cadence group, exact ordered 8192 outputs. Second Book commit is the second all-rank complete transaction definitely after the Book first-send clock, using one-second server log bounds. Each kth completion is the kth sorted actual Book completion, not the kth submitted request. Before/after labels require k within or beyond the observed completion-count bounds, with all ambiguous positions retained. Positive default lead means earlier kth completion. Common client origin retains Prover head start; separate Book origin measures local progression. The observed default second commit is earlier but its Book-local completion progression can lag before and after this commit. The two intervals do not isolate causal effects of one transaction, because batches and sampling/state trajectories differ. No time-subtracted throughput.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('results',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.private,a.results,a.out)
