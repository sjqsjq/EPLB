"""Observed completion lead positions for source-matched Qwen service arms."""
import argparse
from pathlib import Path

from qwen_prover_book_report import check, export, run, save, timings, verify_service


def crossing(a,b):
    lead=[(y-x)*1000 for x,y in zip(a,b)]
    last_nonlead=max((i for i,v in enumerate(lead,1) if v<=0),default=0)
    return dict(first_lead_k=next((i for i,v in enumerate(lead,1) if v>0),None),
                sustained_lead_k=last_nonlead+1 if last_nonlead<len(lead) else None,
                leading_positions=sum(v>0 for v in lead),total_positions=len(lead),
                lead_at_k768_ms=lead[767],lead_at_k4096_ms=lead[4095],lead_at_last_ms=lead[-1])


def report(private,out,concurrency):
    baselines=private/f'q235-prover-book-{concurrency}-post-kv-baselines'
    sources={name:(baselines,name) for name in ('identity','static','eplb')}
    sources.update({name:(private/f'q235-prover-book-{concurrency}-ipc-round-late-prepare-{flag}','aero')
                    for name,flag in [('control','control'),('prepared','8')]})
    reference=None; arms={}
    for label,(folder,method) in sources.items():
        manifest=run.read(folder/'manifest.json'); path=folder/'runs'/f'prefill-prover_book-01-{method}'
        rec=export.read_run(path/'done.json');row=rec[0]
        verify_service(path,row,concurrency=concurrency);events=timings(path,row)
        if reference is None:
            reference=(manifest,rec,events)
        else:
            m,r,e=reference
            check(manifest['code_sha']==m['code_sha'] and manifest['config']==m['config'],'Source or deployment differs')
            check(rec[1]==r[1] and [x[3] for x in events]==[x[3] for x in e],'Inputs or outputs differ')
        arms[label]=events
    rows=[]
    for label in ('control','prepared'):
        for baseline in ('identity','static','eplb','control'):
            if label==baseline:continue
            a,b=arms[label],arms[baseline]
            for scope,lo,hi in [('full_client_origin',0,8192),('book_client_origin',4096,8192),('book_local_origin',4096,8192)]:
                aa=sorted(x[1] for x in a[lo:hi]); bb=sorted(x[1] for x in b[lo:hi])
                if scope=='book_local_origin':
                    aa=[x-a[lo][0] for x in aa];bb=[x-b[lo][0] for x in bb]
                rows.append(dict(concurrency=concurrency,arm=label,baseline=baseline,scope=scope,**crossing(aa,bb)))
    out.mkdir(parents=True,exist_ok=False);save(out/'crossings.csv',list(rows[0]),rows)
    (out/'provenance.md').write_text('All five arms use the same pinned source, exact frozen ordered inputs and exact output agreement. Each kth completion is the kth sorted observed client completion within the indicated scope, not the completion of the kth submitted request. Positive lead means the indicated AERO arm completed earlier than the baseline at the same order statistic. Common client origin retains the prior Prover duration; Book local origin uses each arm\'s own first Book submission. The first and sustained strictly positive lead positions are both reported, and missing crossings remain blank. These describe observed policies and realized batches; they do not subtract any migration, startup or other time to estimate speculative throughput. Raw request records and hashes remain private.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('out',type=Path);p.add_argument('--concurrency',type=int,required=True);a=p.parse_args();report(a.private,a.out,a.concurrency)
