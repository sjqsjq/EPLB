"""Compare the two normal-service startup arms to three source-matched controls."""
import argparse
import math
import statistics
from pathlib import Path

from qwen_prover_book_report import check, export, run, save, timings, verify_service


def report(private,out,*,concurrency=256):
    baselines=private/f'q235-prover-book-{concurrency}-post-kv-baselines'
    sources={name:(baselines,name) for name in ('identity','static','eplb')}
    sources.update({name:(private/f'q235-prover-book-{concurrency}-ipc-round-late-prepare-{flag}','aero') for name,flag in (('control','control'),('prepared','8'))})
    reference=None; rows=[]
    for label,(folder,method) in sources.items():
        manifest=run.read(folder/'manifest.json');path=folder/'runs'/f'prefill-prover_book-01-{method}'
        record=export.read_run(path/'done.json');row=record[0]
        check(row['method']==method and row['code_sha']==manifest['code_sha'],'Method or measured source disagrees with manifest')
        verify_service(path,row,concurrency=concurrency); events=timings(path,row)
        if reference is None:reference=(manifest,record,events)
        else:
            start,base,expected=reference
            check(manifest['code_sha']==start['code_sha'] and manifest['config']==start['config'],'Not a same-source baseline')
            check(all(row[k]==base[0][k] for k in export.GROUP),'Measured conditions differ')
            check(record[1]==base[1] and [e[3] for e in events]==[e[3] for e in expected],'Input or output disagreement')
        for domain,lo,hi in (('full',0,8192),('prover',0,4096),('book',4096,8192),('prover_first768',0,768),('book_first768',4096,4864)):
            cohort=events[lo:hi]; t=sorted(e[2] for e in cohort);duration=row['duration_s'] if domain=='full' else max(e[1] for e in cohort)-min(e[0] for e in cohort)
            rows.append(dict(arm=label,domain=domain,code_sha=row['code_sha'],requests=len(cohort),matching_identity=len(cohort),
                             req_s=len(cohort)/duration,mean_ttft_ms=statistics.mean(t),p90_ttft_ms=t[math.ceil(.9*len(t))-1]))
    out.mkdir(parents=True,exist_ok=False); save(out/'summary.csv',list(rows[0]),rows)
    pairs=[]
    for domain in {r['domain'] for r in rows}:
        groups={r['arm']:r for r in rows if r['domain']==domain}
        for method in ('control','prepared'):
            for base in ('identity','static','eplb'):
                pairs.append(dict(arm=method,baseline=base,domain=domain,**{k+'_change_pct':100*(groups[method][k]/groups[base][k]-1) for k in ('req_s','mean_ttft_ms','p90_ttft_ms')}))
    pairs.sort(key=lambda r:(r['domain'],r['arm'],r['baseline'])); save(out/'pairs.csv',list(pairs[0]),pairs)
    (out/'provenance.md').write_text(f'All five actual C{concurrency} arms use identical pinned source/config, complete 8192 frozen ordered inputs and exact output agreement. Identity has zero redundant experts; static and dynamic EPLB have +16, as specified in the original trial. Two AERO normal-service control/prepared arms differ by startup route SUM only. Baseline arms use the identical runtime without enabling AERO. Each point is a single measured run; historical different-source results remain separate. All signed throughput and TTFT differences are retained.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('private',type=Path);p.add_argument('out',type=Path);p.add_argument('--concurrency',type=int,choices=(64,128,256,512),default=256);a=p.parse_args(); report(a.private,a.out,concurrency=a.concurrency)
