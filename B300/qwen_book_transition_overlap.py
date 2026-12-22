import argparse
import math, statistics as st, sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from B300 import qwen_prover_book_report as pb, qwen_variant_report as vr, qwen_host_trace_report as tr
parser=argparse.ArgumentParser(description='Compare observed completion and migration overlaps in frozen Qwen dual-domain runs')
parser.add_argument('private',type=Path)
parser.add_argument('out',type=Path)
args=parser.parse_args()
p,out=args.private,args.out
out.mkdir(exist_ok=False)
def save(name,rows): pb.save(out/name,list(rows[0]),rows)
def union(ints):
    result=[]
    for a,b in sorted(ints):
        if result and a<=result[-1][1]: result[-1]=(result[-1][0],max(b,result[-1][1]))
        else: result.append((a,b))
    return result
def ov(a,b,ints): return sum(max(0,min(b,y)-max(a,x)) for x,y in ints)
def p90(x): return sorted(x)[math.ceil(.9*len(x))-1]
def get(folder,method='aero'):
    path=folder/'runs'/f'prefill-prover_book-01-{method}'
    rec=pb.export.read_run(path/'done.json')
    pb.verify_service(path,rec[0],concurrency=128)
    return path,rec,pb.timings(path,rec[0])
refpath,ref,refevents=get(p/'q235-prover-book-01','identity')
arms={}
for m in ('identity','aero','static','eplb'):
    t,r,e=get(p/'q235-prover-book-01',m)
    assert r[1]==ref[1] and [x[3] for x in e]==[x[3] for x in refevents]
    arms['original-'+m]=(r,e)
trace_names=['round-trace','round-window-trace','round-window-prepare-control','round-window-prepare-8']
names=trace_names+['round','event','event-audit','prebuild','prebuild-audit']
cohorts=[]; commits=[]; profiles=[]; crossover=[]; summaries=[]
for name in names:
    folder=p/f'q235-prover-book-128-ipc-{name}'
    path,rec,e=get(folder)
    assert rec[1]==ref[1] and [x[3] for x in e]==[x[3] for x in refevents]
    arms[name]=(rec,e)
    row=rec[0]; config=pb.run.read(folder/'variant.json')
    client=pb.run.read(path/'summary.json'); origin=client.get('start_perf_ns',0)
    book=e[4096][0]*1000
    events=pb.timeline(path,e,row)
    prof,_=vr.profile(path,row['commits'],True,events)
    windows=[x['window'] for x in events if x['event']=='commit']
    byrank=defaultdict(list); clocks={}
    for line in (path/'server.log').open(errors='replace'):
        rank=pb.engine._RANK.search(line)
        if not rank: continue
        rank=int(rank[1])
        if m:=tr.CLOCK.search(line): clocks[rank]=int(m[2])-int(m[1])-(client['start_unix_ns']-origin)
        if m:=tr.MIGRATE.search(line):
            byrank[rank,m[1]].append(((int(m[2])-origin)/1e6,(int(m[3])-origin)/1e6))
    exact=name in trace_names
    intervals=[]
    if exact:
        assert set(clocks)==set(range(8)) and max(map(abs,clocks.values()))<50_000_000
        assert all(len(byrank[r,o])==len(windows) for r in range(8) for o in ('stage','commit','install'))
    for i,w in enumerate(windows):
        pr=[x for x in prof if x['window']==w]
        event=next(x for x in events if x['window']==w and x['event']=='commit')
        issue=next(x for x in events if x['window']==w and x['event']=='issue')
        d=dict(arm=name,audit=int(config['flags']['AERO_VERIFY_MIGRATION_BYTES']),commit_index=i+1,window=w,pairs=event['pairs'],requested_bytes_sum=sum(x['requested_bytes'] for x in pr),issue_sent_low=issue['sent_low'],issue_sent_high=issue['sent_high'],commit_sent_low=event['sent_low'],commit_sent_high=event['sent_high'])
        for phase in ['describe_ms','acquire_ms','enqueue_ms','wait_ms','install_ms','rendezvous_ms','metadata_host_ms']:
            d[phase+'_max']=max(x[phase] for x in pr); d[phase+'_min']=min(x[phase] for x in pr)
        if exact:
            local=[byrank[r,o][i] for r in range(8) for o in ('stage','commit')]
            intervals.extend(local)
            merged=union(local)
            d.update(stage_start_rel_book_ms=min(byrank[r,'stage'][i][0] for r in range(8))-book,
                     all_rank_commit_end_rel_book_ms=max(byrank[r,'commit'][i][1] for r in range(8))-book,
                     union_ms=sum(b-a for a,b in merged))
        else:
            d.update(stage_start_rel_book_ms='',all_rank_commit_end_rel_book_ms='',union_ms='')
        commits.append(d)
    ints=union(intervals)
    for cohort,lo,hi in [('book-first768',4096,4864),('book-rest3328',4864,8192),('prover-first768',0,768),('prover-rest3328',768,4096)]:
        section=e[lo:hi]; ttft=[a[2] for a in section]
        overlap=[ov(a*1000,a*1000+t,ints) for a,_,t,_ in section] if exact else []
        cohorts.append(dict(arm=name,audit=int(config['flags']['AERO_VERIFY_MIGRATION_BYTES']),cohort=cohort,requests=len(section),mean_ttft_ms=st.mean(ttft),p90_ttft_ms=p90(ttft),span_s=max(a[1] for a in section)-min(a[0] for a in section),mean_stage_commit_intersection_ms=st.mean(overlap) if exact else '',p90_stage_commit_intersection_ms=p90(overlap) if exact else '',requests_with_intersection=sum(x>0 for x in overlap) if exact else '',sum_request_intersection_ms=sum(overlap) if exact else ''))
    summaries.append(dict(arm=name,requests=8192,matching_identity=8192,code_sha=row['code_sha'],throughput=row['requests_per_s'],mean_ttft_ms=row['mean_ttft_ms'],p90_ttft_ms=p90([x[2] for x in e]),commits=row['commits'],pairs=row['committed_pairs']))
def crossings(a,b):
    d=[y-x for x,y in zip(a,b)]; trailing=next((i+2 for i in range(len(d)-1,-1,-1) if d[i]<=0),1)
    return dict(first_lead_k=next((i+1 for i,x in enumerate(d) if x>0),''),sustained_lead_k=trailing if trailing<=len(d) else '',lead_at_last_ms=d[-1]*1000,leading_positions=sum(x>0 for x in d))
for name,(r,e) in arms.items():
    if name=='original-identity': continue
    for control in ('original-identity','original-static','original-eplb','round-window-trace','round-window-prepare-control'):
        if name==control: continue
        rr,ee=arms[control]
        for scope,lo,hi in [('full',0,8192),('book-common-start',4096,8192),('book-local-start',4096,8192)]:
            a=sorted(x[1] for x in e[lo:hi]); b=sorted(x[1] for x in ee[lo:hi])
            if scope=='book-local-start':
                a=[x-e[lo][0] for x in a]; b=[x-ee[lo][0] for x in b]
            crossover.append(dict(arm=name,control=control,scope=scope,same_code=r[0]['code_sha']==rr[0]['code_sha'],**crossings(a,b)))
save('cohorts.csv',cohorts);save('commits.csv',commits);save('completion_crossings.csv',crossover);save('summary.csv',summaries)
for x in cohorts:
    if x['cohort'].startswith('book'): print(x)
for x in commits:
    if x['commit_index']>=4 and x['arm'] in trace_names: print(x['arm'],x['commit_index'],x['window'],x['pairs'],x['requested_bytes_sum'],x['union_ms'],x['stage_start_rel_book_ms'],x['all_rank_commit_end_rel_book_ms'],x['describe_ms_max'],x['install_ms_max'],x['rendezvous_ms_max'],x['wait_ms_max'])
