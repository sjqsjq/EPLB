"""Conditional drained dual-domain comparison after both actual sparse service gates."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import client
import engine
import modern
import run
from model_commit_progress import commit_bounds
from model_formal_arm_report import evidence, native_eplb_evidence, report as single_report, write_csv
from model_sparse_handle_service import CASES, activation, paths
from v3_dual_canonical import probes


def location(root, mid):
    private, _, single, _, _ = paths(root, mid)
    stream = private / f'{mid}-dual-formal-input-02/prover_book-8192-1024-1.jsonl'
    return single, private / f'{mid}-sparse-dual-{CASES[mid][1]}', stream


def prepare(root, mid):
    single, folder, stream = location(root, mid)
    if not run.read(single/'gate.json')['passed']:
        raise ValueError('Actual fixed sparse migration gate failed')
    folder.mkdir(exist_ok=False)
    gates = []
    mode=run.read(single/'manifest.json')['mode']
    for domain in ('prover','book'):
        report = single_report(root,mid,CASES[mid][1],domain,'aero',folder/f'{domain}-single-gate')
        active, _ = activation(single/f'{domain}-aero',mode)
        if report['scope'] != 'validated_online' or not active:
            raise ValueError(f'{domain} has no exact measured sparse migration service')
        gates.append(report)
    config = client.prepare(stream)[1]
    if (config['scenario'],config['count'],config['input_len'],config['output_len']) != ('prover_book',8192,1024,1):
        raise ValueError('Unexpected frozen dual workload')
    run.write(folder/'manifest.json',dict(model=mid,session=CASES[mid][1],single_domain_gates=gates,
              workload_sha256=config['workload_sha256'],model_manifest=run.read(single/'manifest.json'),
              phases=[4096,4096],concurrency=128,probes=4))


def launch(root, mid, arm, end):
    single, folder, stream = location(root,mid)
    manifest = run.read(folder/'manifest.json')
    if end-time.time()<8100:
        raise RuntimeError('Startup reserve reached')
    if arm not in ('identity','repeat'):
        repeat = assess(root,mid,'repeat')[0]
        if repeat['scope']!='validated_control':
            raise ValueError('Fresh same-stream native repeat did not pass')
    template = single/f'book-{arm if arm in ("identity","repeat","aero") else "identity"}'/'launch.json'
    source = run.read(template)
    cmd, flags = source['argv'], source['flags']
    flags.update(PYTHONPATH=str(single/'formal-runtime'),AERO_SPARSE_NATIVE_HANDLE=manifest['model_manifest']['mode'])
    if flags.get('AERO_VERIFY_MIGRATION_BYTES')!='0' or flags.get('AERO_VERIFY_NATIVE_RANK')!='0':
        raise ValueError('Heavy tracing is forbidden for formal timing')
    if arm in ('static','eplb'):
        if '--ep-num-redundant-experts' in cmd:
            cmd[cmd.index('--ep-num-redundant-experts')+1]='16'
        else:
            cmd+=['--ep-num-redundant-experts','16']
        if arm=='static':
            profile=stream.parent/'independent-pooled-profile.json'
            meta=run.read(profile.with_suffix('.metadata.json'))
            if (not meta['disjoint_from_test'] or meta['profile_sha256']!=run.sha(profile)
                    or meta['dual_workload_sha256']!=manifest['workload_sha256']):
                raise ValueError('Independent pooled profile provenance differs')
            cmd+=['--init-expert-location',str(profile)]
        else:
            cmd+=['--enable-eplb','--eplb-rebalance-num-iterations','100','--expert-distribution-recorder-buffer-size','32']
    dest=folder/arm
    dest.mkdir()
    if arm=='static':
        run.write(dest/'static-profile.json',meta)
    if client.prepare(stream)[1]['workload_sha256']!=manifest['workload_sha256']:
        raise ValueError('Frozen actual dual stream differs')
    run.write(dest/'launch.json',dict(argv=cmd,flags=flags,workload_sha256=manifest['workload_sha256']))
    run.event(folder,'starting',trial=arm)
    url=f'http://127.0.0.1:{cmd[cmd.index("--port")+1]}'
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            model=(root/'models'/mid).resolve()
            limit=min(end-2700,time.time()+480)
            if mid=='v3':
                run.ready(proc,url,model,dest/'server.log',limit)
            else:
                modern.ready(proc,url,model,limit,dest/'server.log')
            run.event(folder,'measuring',trial=arm)
            argv=[sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                  '--concurrency','128','--probes','4','--out',str(dest)]
            if arm!='identity':
                argv+=['--reference',str(folder/'identity')]
            with (dest/'client.log').open('w') as fp:
                subprocess.run(argv,stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(900,end-2700-time.time()))
        finally:
            run.stop(proc)
            run.write(dest/'audit.json',engine.audit(dest/'server.log','identity' if arm=='repeat' else arm))
    run.write(dest/'done.json',dict(completed=True))
    run.event(folder,'done',trial=arm)


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').open()] if (path/'requests.jsonl').is_file() else []


def assess(root,mid,arm):
    _,folder,stream=location(root,mid)
    path=folder/arm
    summary=run.read(path/'summary.json') if (path/'summary.json').is_file() else {}
    actual, ref=records(path),records(folder/'identity')
    repeat=records(folder/'repeat')
    jobs,config=client.prepare(stream)
    complete=len(actual)==8192 and summary.get('completed')==8192 and not summary.get('errors')
    indices=[r['index'] for r in actual]
    if indices!=sorted(set(indices)) or any(not 0<=i<len(jobs) for i in indices) or any(
            r['input_sha256']!=jobs[r['index']][0]['input_sha256'] or r['domain']!=jobs[r['index']][0]['domain'] for r in actual):
        raise ValueError('Actual ordered dual request identity differs')
    paired=complete and len(ref)==8192 and not any('error' in r for r in ref)
    exact=round(8192*client.agreement(actual,ref)) if paired else None
    exact_repeat=round(8192*client.agreement(actual,repeat)) if complete and len(repeat)==8192 and not any('error' in r for r in repeat) else None
    probes_exact=probes(path) is not None and probes(path)==probes(folder/'identity')
    rank_rows, rank_valid=evidence(path,arm)
    audit=engine.audit(path/'server.log','identity' if arm=='repeat' else arm) if (path/'server.log').is_file() else {}
    full_eplb,timed_eplb=0,0
    eplb_rows=[]
    if arm=='eplb':
        eplb_rows,full_eplb,timed_eplb=native_eplb_evidence(path,summary)
    mode=run.read(folder/'manifest.json')['model_manifest']['mode']
    sparse,sparse_rows=activation(path,mode) if arm=='aero' and (path/'server.log').is_file() else (False,[])
    timed=[]
    if arm=='aero' and complete and summary.get('start_unix_ns') is not None:
        timed=[x for x in commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
               if x[3] is not None and x[3]>=0 and x[4]<=summary['duration_s']]
    real_aero=bool(sparse and timed and audit.get('active') and audit.get('sampled_forwards') and audit.get('searches')
                   and audit.get('issued_pairs')==audit.get('committed_pairs') and not audit.get('staging_skips'))
    capacity=len(rank_rows)==8 and all(r['kv_allocation_events'] or r['dsv4_pool_events'] for r in rank_rows)
    pool_keys=('kv_tokens','dsv4_max_num_reqs','dsv4_full_logical_tokens','dsv4_swa_tokens',
               'dsv4_c4_tokens','dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state')
    native_ranks,_=evidence(folder/'identity','identity')
    repeat_ranks,_=evidence(folder/'repeat','repeat')
    actual_pools={r['rank']:tuple(r[k] for k in pool_keys) for r in rank_rows}
    reference_pools={r['rank']:tuple(r[k] for k in pool_keys) for r in native_ranks}
    repeat_pools={r['rank']:tuple(r[k] for k in pool_keys) for r in repeat_ranks}
    pools_match=capacity and actual_pools==reference_pools
    repeat_pools_match=capacity and actual_pools==repeat_pools
    static_actual=arm=='static' and capacity and all(r['native_static_initialization_records'] for r in rank_rows)
    drained=complete and max(r['end_s'] for r in actual[:4096])<=min(r['start_s'] for r in actual[4096:])
    valid=bool(complete and drained and exact==8192 and probes_exact and rank_valid and capacity
               and summary.get('valid') and (path/'done.json').exists() and summary['workload_sha256']==config['workload_sha256']
               and (arm!='aero' or (exact_repeat==8192 and (pools_match or repeat_pools_match)))
               and (arm!='aero' or real_aero) and (arm!='eplb' or timed_eplb) and (arm!='static' or static_actual))
    phases=[]
    if complete:
        for domain,begin in (('prover',0),('book',4096)):
            rows=actual[begin:begin+4096]
            start=min(r['start_s'] for r in rows);finish=max(r['end_s'] for r in rows)
            ttft=sorted(r['ttft_ms'] for r in rows)
            phases.append(dict(domain=domain,count=len(rows),first_send_s=start,last_completion_s=finish,
                          observed_requests_per_s=len(rows)/(finish-start),mean_ttft_ms=sum(ttft)/len(ttft),
                          p90_ttft_ms=ttft[math.ceil(.9*len(ttft))-1],
                          exact_outputs=round(4096*client.agreement(rows,ref[begin:begin+4096])) if paired else '',
                          definitely_timed_commits=sum(x[3]>=start and x[4]<=finish for x in timed),
                          definitely_timed_pairs=sum(x[1] for x in timed if x[3]>=start and x[4]<=finish)))
    row=dict(method=arm,scope=('native' if arm=='identity' else 'validated_online' if arm=='aero' else 'validated_control') if valid else 'diagnostic',
             completed=summary.get('completed'),errors=summary.get('errors'),unsubmitted=summary.get('unsubmitted'),
             ordered_exact_outputs=exact,ordered_exact_to_repeat=exact_repeat,
             serial_probes_exact=probes_exact,drained_phase_boundary=drained,
             observed_requests_per_s=8192/summary['duration_s'] if complete else '',
             validated_requests_per_s=summary.get('requests_per_s') if valid else '',rank_transaction_proof=rank_valid,
             all_rank_capacity_observed=capacity,capacity_matches_native=pools_match,capacity_matches_repeat=repeat_pools_match,
             actual_sparse_all_ranks=sparse,actual_routes=audit.get('sampled_forwards'),
             actual_searches=audit.get('searches'),actual_commits=audit.get('commits'),actual_pairs=audit.get('committed_pairs'),
             definitely_timed_commits=len(timed),definitely_timed_pairs=sum(x[1] for x in timed),
             staging_skips=audit.get('staging_skips'),actual_static_initialization=static_actual,
             all_rank_native_eplb_updates=full_eplb,definitely_timed_native_eplb_updates=timed_eplb)
    mismatches=[dict(index=r['index'],domain=r['domain'],start_s=r['start_s'],end_s=r['end_s'])
                for r,b in zip(actual,ref) if r.get('output_sha256')!=b.get('output_sha256')] if paired else []
    return row,phases,rank_rows,sparse_rows,eplb_rows,mismatches


def report(root,mid,arm,out):
    _,folder,_=location(root,mid)
    row,phases,ranks,sparse,eplb,mismatches=assess(root,mid,arm)
    out.mkdir(parents=True,exist_ok=False)
    for filename,values in [('summary.csv',[row]),('phases.csv',phases),('rank-evidence.csv',ranks),
                            ('sparse-layers.csv',sparse),('native-eplb-events.csv',eplb),('mismatch-positions.csv',mismatches)]:
        write_csv(out/filename,values)
    manifest=run.read(folder/'manifest.json')
    run.write(out/'manifest.json',dict(model=mid,session=manifest['session'],workload_sha256=manifest['workload_sha256'],
              model_manifest=manifest['model_manifest']))
    if (folder/arm/'static-profile.json').is_file():
        run.write(out/'static-profile.json',run.read(folder/arm/'static-profile.json'))
    (out/'provenance.md').write_text('Actual single-service drained 4096 Prover then 4096 Book C128 EP8. '
        'Both single-domain sparse arms must first pass native output, serial, actual transaction and timed commit gates. '
        'Fresh native dual Identity and Repeat precede candidate arms. Exact sparse AERO outputs must match both and '
        'actual capacity must match at least one native control; both capacity comparisons are recorded. '
        'Dual phases share service state and clock; '
        'each phase is measured from its first send through its last completion. Static uses the separately captured '
        'pooled profile and dynamic uses actual native +16 rebalance. Failed outputs and timing are retained as diagnostic.\n')
    print(json.dumps(row))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--model',required=True,choices=CASES)
    parser.add_argument('--arm',choices=('identity','repeat','aero','static','eplb'))
    parser.add_argument('--until')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    if args.action=='prepare':
        prepare(args.root,args.model)
    elif args.action=='report':
        report(args.root,args.model,args.arm,args.out)
    else:
        def interrupted(*_):
            raise TimeoutError('Dual arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        launch(args.root,args.model,args.arm,run.deadline(args.until))
