"""Export independently checked single-domain formal arms and exact native pairing."""
import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
import re

import client
import engine
import run
from v3_dual_canonical import probes
from model_commit_progress import commit_bounds


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def evidence(path,method):
    log=path/'server.log';ranks={r:dict(rank=r,issues=[],commits=[],kv=[],dsv4_pools=[],dsv4_max_requests=[],static_init=0) for r in range(8)}
    if not log.exists():return [],False
    for line in log.open(errors='replace'):
        match=engine._RANK.search(line)
        if not match:continue
        e=ranks[int(match[1])]
        if m:=engine._ISSUE.search(line):e['issues'].append(int(m[2]))
        if m:=engine._COMMIT.search(line):e['commits'].append((int(m[1]),int(m[3])))
        if m:=re.search(r'KV Cache is allocated\..*?#tokens:\s*(\d+)',line):e['kv'].append(int(m[1]))
        if m:=re.search(r'DSV4 pool sizes: full=(\d+), swa=(\d+), c4=(\d+), c128=(\d+), c4_state=(\d+), c128_state=(\d+)',line):e['dsv4_pools'].append(tuple(map(int,m.groups())))
        if m:=re.search(r'Initialize DeepSeekV4TokenToKVPool with max_num_reqs=(\d+)',line):e['dsv4_max_requests'].append(int(m[1]))
        e['static_init']+=int('init_expert_location from init_by_eplb' in line)
    rows=[];valid=True
    for rank,e in ranks.items():
        issues=e['issues'];commits=e['commits'];pairs=[x[0] for x in commits]
        same=issues==pairs and all(total==sum(pairs[:i+1]) for i,(_,total) in enumerate(commits))
        if method=='aero' and (not pairs or not same or pairs!=[x[0] for x in ranks[0]['commits']]):valid=False
        if method in ('identity','repeat','static') and (issues or commits):valid=False
        rows.append(dict(rank=rank,issued=len(issues),committed=len(commits),committed_pairs=sum(pairs),
                         ordered_issue_commit_equal=same,kv_tokens=e['kv'][-1] if e['kv'] else '',
                         kv_allocation_events=len(e['kv']),native_static_initialization_records=e['static_init'],
                         dsv4_pool_events=len(e['dsv4_pools']),dsv4_max_num_reqs=e['dsv4_max_requests'][-1] if e['dsv4_max_requests'] else '',
                         **dict(zip(('dsv4_full_logical_tokens','dsv4_swa_tokens','dsv4_c4_tokens','dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state'),e['dsv4_pools'][-1] if e['dsv4_pools'] else ('',)*6))))
    return rows,valid


def native_eplb_evidence(path, summary):
    events={rank:{'start':[], 'end':[]} for rank in range(8)}
    rows=[]
    if not (path/'server.log').is_file():return rows,0,0
    first=summary.get('start_unix_ns');duration=summary.get('duration_s')
    for line in (path/'server.log').open(errors='replace'):
        rank_match=engine._RANK.search(line)
        event=re.search(r'\[EPLBManager\] rebalance (start|end)(?: time=([0-9.]+)s)?',line)
        stamp=re.match(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})',line)
        if not rank_match or not event or not stamp:continue
        rank=int(rank_match[1]);kind=event[1]
        timestamp=dt.datetime.strptime(stamp[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc).timestamp()
        lower=timestamp-first/1e9 if first is not None else None
        upper=lower+1 if lower is not None else None
        events[rank][kind].append(timestamp)
        rows.append(dict(rank=rank,event=kind,ordinal=len(events[rank][kind]),timestamp_utc=stamp[1],
                         lower_s_from_first_send=lower,upper_s_from_first_send=upper,reported_duration_s=event[2]))
    counts={len(e['start']) for e in events.values()}|{len(e['end']) for e in events.values()}
    if len(counts)!=1:return rows,0,0
    count=next(iter(counts));timed=0
    for index in range(count):
        starts=[e['start'][index] for e in events.values()];ends=[e['end'][index] for e in events.values()]
        if any(b<a for a,b in zip(starts,ends)):return rows,0,0
        if first is not None and duration is not None and min(starts)>=first/1e9 and max(ends)+1<=first/1e9+duration:timed+=1
    return rows,count,timed


def report(root,mid,session,domain,arm,out):
    private=(root/'private').resolve();folder=private/f'{mid}-fixed-cohort-{session}';path=folder/f'{domain}-{arm}'
    if not path.exists():raise FileNotFoundError('No actual formal arm')
    summary=run.read(path/'summary.json') if (path/'summary.json').exists() else {};launch=run.read(path/'launch.json') if (path/'launch.json').exists() else {}
    reference=folder/f'{domain}-identity';manifest=run.read(folder/'manifest.json')
    complete=bool((path/'done.json').exists() and summary.get('valid') and summary.get('completed')==4096 and summary.get('errors')==0)
    all_observed=summary.get('completed')==4096 and summary.get('errors')==0 and (path/'requests.jsonl').is_file() and (reference/'requests.jsonl').is_file()
    exact=0;probes_exact=False;tail=None;rows=[];mismatches=[]
    observed_rate=summary.get('requests_per_s');observed_mean=summary.get('mean_ttft_ms')
    if all_observed:
        stream=private/f'{mid}-fixed-formal-input-01/{domain}-4096-1024-1.jsonl';jobs,config=client.prepare(stream)
        if config['workload_sha256']!=summary['workload_sha256']:raise ValueError('Formal workload digest differs')
        records=list(map(json.loads,(path/'requests.jsonl').open()));ref=list(map(json.loads,(reference/'requests.jsonl').open()))
        if len(records)!=4096 or any(r['input_sha256']!=jobs[i][0]['input_sha256'] or r['index']!=i for i,r in enumerate(records)):
            raise ValueError('Formal actual request order differs')
        if len(ref)!=4096 or any(r.get('error') or r.get('input_sha256')!=b.get('input_sha256') or r.get('index')!=b.get('index') or 'output_sha256' not in r or 'output_sha256' not in b for r,b in zip(records,ref)):
            raise ValueError('Formal native reference or actual output records are incomplete')
        exact=int(client.agreement(records,ref)*4096)
        mismatches=[dict(index=r['index'],actual_start_s=r['start_s'],actual_completion_s=r['end_s'],
                         native_start_s=b['start_s'],native_completion_s=b['end_s'])
                    for r,b in zip(records,ref) if r['output_sha256']!=b['output_sha256']]
        probes_exact=probes(path) is not None and probes(path)==probes(reference)
        vals=sorted(r['ttft_ms'] for r in records);tail=vals[math.ceil(.9*len(vals))-1]
        if observed_rate is None and summary.get('duration_s',0)>0:observed_rate=len(records)/summary['duration_s']
        if observed_mean is None:observed_mean=sum(vals)/len(vals)
    audit=engine.audit(path/'server.log','identity' if arm=='repeat' else arm) if (path/'server.log').exists() else {}
    ranks,rank_valid=evidence(path,arm)
    eplb_events,eplb_full_rank,eplb_timed=native_eplb_evidence(path,summary) if arm=='eplb' else ([],0,0)
    actual_migration=bool(arm=='aero' and rank_valid and audit.get('active') and audit.get('sampled_forwards') and audit.get('searches')
                          and audit.get('commits',0)>0 and audit.get('issued_pairs')==audit.get('committed_pairs') and not audit.get('staging_skips'))
    timed_commits=[]
    if all_observed and actual_migration:
        events=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
        timed_commits=[event for event in events if event[3] is not None and event[3]>=0 and event[4]<=summary['duration_s']]
    valid=complete and exact==4096 and probes_exact and rank_valid and (arm!='aero' or bool(timed_commits)) and (arm!='eplb' or (audit.get('eplb_updates',0)>0 and eplb_timed>0))
    flags=launch.get('flags',{});runtime=Path(flags['PYTHONPATH']) if flags.get('PYTHONPATH') else None
    source={}
    if runtime:
        for name in ('model_executor/model_runner.py','layers/moe/topk.py','layers/moe/moe_runner/deep_gemm.py','layers/moe/token_dispatcher/deepep.py','layers/moe/native_rank_reduce.py'):
            f=runtime/'sglang/srt'/name
            if f.is_file():source[name]=run.sha(f)
    meta=dict(model=mid,model_revision=manifest['model_revision'],index_sha256=manifest['index_sha256'],runtime_version=manifest['runtime_version'],
              domain=domain,method=arm,ep=8,concurrency=128,requests=4096,input_len=1024,output_len=1,probes=4,
              workload_sha256=summary.get('workload_sha256',launch.get('workload_sha256')),canonical=flags.get('AERO_CANONICAL_MOE_SUM'),
              original_rank=flags.get('AERO_NATIVE_RANK_REDUCE'),modern_aero=flags.get('B300_MODERN_AERO'),
              source_sha256_at_report=source)
    row=dict(domain=domain,method=arm,complete=complete,actual_completed=summary.get('completed'),actual_errors=summary.get('errors'),actual_unsubmitted=summary.get('unsubmitted'),all_ordered_outputs_observed=all_observed,exact_outputs=exact if all_observed else '',serial_probes_exact=probes_exact,
             actual_migration=actual_migration,definitely_timed_commits=len(timed_commits),
             definitely_timed_pairs=sum(event[1] for event in timed_commits),rank_transaction_proof=rank_valid,scope='native' if valid and arm=='identity' else 'validated_online' if valid and arm=='aero' else 'validated_control' if valid else 'diagnostic',
             observed_requests_per_s=observed_rate,observed_mean_ttft_ms=observed_mean,observed_p90_ttft_ms=tail,
             observed_duration_s=summary.get('duration_s'),validated_requests_per_s=summary.get('requests_per_s') if valid else '',
             actual_route_samples=audit.get('sampled_forwards'),planner_searches=audit.get('searches'),candidate_checks=audit.get('candidate_checks'),
             actual_commits=audit.get('commits'),actual_pairs=audit.get('committed_pairs'),actual_stage_commit_host_ms=audit.get('host_ms'),
             native_eplb_updates=audit.get('eplb_updates'),native_eplb_full_rank_updates=eplb_full_rank,native_eplb_definitely_timed_updates=eplb_timed,generic_warnings='; '.join(audit.get('warnings',[])))
    out.mkdir(parents=True,exist_ok=True);write_csv(out/'summary.csv',[row]);write_csv(out/'rank-evidence.csv',ranks);write_csv(out/'mismatch-positions.csv',mismatches);write_csv(out/'native-eplb-rank-events.csv',eplb_events)
    if (path/'recovery.json').exists():run.write(out/'recovery.json',run.read(path/'recovery.json'))
    run.write(out/'manifest.json',meta)
    if (path/'static-profile.json').exists():run.write(out/'static-profile.json',run.read(path/'static-profile.json'))
    (out/'provenance.md').write_text('Single-domain native serving at fixed 4096×1024/1 C128 EP8, after a separately accepted fixed-cohort migration diagnostic. Actual measurement is outside heavy route/operand/byte tracing. All available observed metrics are retained even if native ordered output or serial probe equality fails. For a client marked invalid solely by a serial-probe failure but with all 4096 ordered output records, diagnostic request rate and mean are recomputed directly from actual client duration and request TTFT; no done marker or validated metric is synthesized. AERO validated timing additionally requires complete actual route collection, planning and matched live transaction sequence on each of eight ranks, with at least one full commit definitely within the actual client timing interval. Native EPLB must show an actual complete all-rank rebalance definitely within the client measurement interval; per-rank start and end log seconds and durations are included where present. Rank KV allocations are actual logged capacities where available. DSV4 full logical, sliding-window, compressed C4/C128 and state pools are reported separately from ordinary KV allocations. The runtime source digest was checked at reporting time; raw records and logs remain private.\n')
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--model',choices=('v3','glm53','v41flash'),required=True)
    p.add_argument('--session',required=True);p.add_argument('--domain',choices=('prover','book'),required=True);p.add_argument('--arm',choices=('identity','repeat','aero','static','eplb'),required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(json.dumps(report(a.root,a.model,a.session,a.domain,a.arm,a.out)))
