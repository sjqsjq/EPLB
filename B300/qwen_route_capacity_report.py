"""Compare C256 zero-replica and +16 controls on the pinned service runtime."""
import argparse
import math
import statistics
from pathlib import Path

from qwen_dual_supplement import verify_control
from qwen_prover_book_capacity import read_arm
from qwen_prover_book_report import check, export, run, save, timings, verify_service


def report(private,out,all_replicas=False):
    base=private/'q235-prover-book-256-post-kv-baselines'
    zero=private/'q235-prover-book-256-post-kv-baselines-zero'
    arms=[('identity',base,'identity',0),('static16',base,'static',16),('eplb16',base,'eplb',16),
          ('static0',zero,'static',0),('eplb0',zero,'eplb',0),
          ('control',private/'q235-prover-book-256-ipc-round-late-prepare-control','aero',0),
          ('prepared',private/'q235-prover-book-256-ipc-round-late-prepare-8','aero',0)]
    if all_replicas:
        for count in (8,32):
            for method in ('static','eplb'):
                label=method+str(count);arms.append((label,private/f'q235-prover-book-256-{label}',method,count))
    rows=[];reference=None;capacity=[]
    for label,folder,method,redundant in arms:
        path=folder/'runs'/f'prefill-prover_book-01-{method}';manifest=run.read(folder/'manifest.json')
        rec=export.read_run(path/'done.json');row=rec[0];verify_service(path,row,concurrency=256);events=timings(path,row)
        if reference is None:reference=(manifest,rec,events)
        else:
            m,r,e=reference
            check(manifest['code_sha']==m['code_sha'] and manifest['config']==m['config'],'Source/config differs')
            check(rec[1]==r[1] and [x[3] for x in events]==[x[3] for x in e],'Ordered input or output differs')
        if method in ('static','eplb'):verify_control(path,label,row)
        kv,_=read_arm(path,method,concurrency=256)
        capacity.append(dict(arm=label,redundant_experts=redundant,kv_pool_min_tokens=kv['min_kv_pool_tokens'],kv_pool_max_tokens=kv['max_kv_pool_tokens'],eplb_updates=row['eplb_updates'],aero_commits=row['commits'],aero_pairs=row['committed_pairs']))
        for domain,lo,hi in [('full',0,8192),('prover',0,4096),('book',4096,8192),('prover_first768',0,768),('book_first768',4096,4864)]:
            part=events[lo:hi];ttft=sorted(x[2] for x in part);duration=row['duration_s'] if domain=='full' else max(x[1] for x in part)-min(x[0] for x in part)
            rows.append(dict(arm=label,domain=domain,code_sha=row['code_sha'],requests=len(part),exact_outputs=len(part),req_s=len(part)/duration,mean_ttft_ms=statistics.mean(ttft),p90_ttft_ms=ttft[math.ceil(.9*len(ttft))-1]))
    pairs=[]
    for domain in sorted({r['domain'] for r in rows}):
        group={r['arm']:r for r in rows if r['domain']==domain}
        comparison=[('static0','static16'),('eplb0','eplb16'),('control','static0'),('control','eplb0'),('prepared','static0'),('prepared','eplb0')]
        if all_replicas:
            for method in ('static','eplb'):
                comparison.extend(('prepared',method+str(n)) for n in (8,16,32))
                comparison.extend((method+str(n),method+'16') for n in (8,32))
                comparison.extend((method+str(n),method+'0') for n in (8,16,32))
        for a,b in comparison:
            pairs.append(dict(arm=a,baseline=b,domain=domain,**{k+'_change_pct':100*(group[a][k]/group[b][k]-1) for k in ('req_s','mean_ttft_ms','p90_ttft_ms')}))
    out.mkdir(parents=True,exist_ok=False);save(out/'summary.csv',list(rows[0]),rows);save(out/'pairs.csv',list(pairs[0]),pairs);save(out/'capacity.csv',list(capacity[0]),capacity)
    (out/'provenance.md').write_text(('The eleven C256 arms' if all_replicas else 'The seven C256 arms')+' share the identical pinned service runtime, frozen inputs and all 8192 exact outputs. The two extra native EPLB controls explicitly set zero redundant experts and verify the effective server arguments and native update/placement evidence. Capacity compares logged actual KV tokens and recorded native updates or AERO commits. Changing redundant expert count changes both possible placement/replication and memory allocation, so comparisons describe the observed same-source policies at '+('zero, +8, +16 and +32 redundancy. These measurements do not isolate KV capacity alone.' if all_replicas else 'zero and +16 redundancy rather than an intervention on KV capacity alone.')+' All signed observed full/segment metrics are retained; historical different-source runs are excluded.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('out',type=Path);p.add_argument('--all-replicas',action='store_true');a=p.parse_args();report(a.private,a.out,a.all_replicas)
