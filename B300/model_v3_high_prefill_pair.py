"""Paired high-prefill V3 legacy persistent pool and same-stack canonical native control."""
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
from model_commit_progress import commit_bounds
from model_flash_native_concurrency import prefill_evidence
from model_formal_arm_report import evidence,write_csv
from model_v3_persistent_policy import placement_gate
import run
from v3_dual_canonical import probes

CAP=1572864
CHUNK=32768
CONCURRENCY=256


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v3-fixed-cohort-10',private/'v3-persistent-c256-chunk32768-01'


def prepare(root):
    _,source,folder=paths(root)
    if not run.read(source/'prover-aero/persistent-formal-gate.json')['passed']:
        raise ValueError('Prior actual V310 exact online gate missing')
    if not (source/'prover-matched-native/summary.json').is_file():
        raise ValueError('Prior actual same-stack native source missing')
    folder.mkdir(exist_ok=False)
    run.write(folder/'manifest.json',dict(model='v3',domain='prover',concurrency=CONCURRENCY,global_chunked_prefill=CHUNK,
        requested_kv_tokens=CAP,canonical=1,original_rank=1,persistent_pool_source=source.name,
        native_source_launch_sha256=run.sha(source/'prover-matched-native/launch.json'),
        aero_source_launch_sha256=run.sha(source/'prover-aero/launch.json'),same_isolated_runtime=True))


def records(path):return [json.loads(line) for line in (path/'requests.jsonl').open()]


def execute(root,arm,end):
    private,source,folder=paths(root)
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    if arm=='aero' and not (folder/'native/done.json').is_file():raise ValueError('Actual matched native baseline gate missing')
    launch=run.read(source/('prover-matched-native' if arm=='native' else 'prover-aero')/'launch.json')
    cmd,flags=launch['argv'],launch['flags']
    if flags.get('AERO_CANONICAL_MOE_SUM')!='1' or flags.get('AERO_NATIVE_RANK_REDUCE')!='1':
        raise ValueError('Expected canonical original-rank path')
    flags['PYTHONPATH']=str(source/'formal-runtime')
    for key,value in (('--max-total-tokens',CAP),('--chunked-prefill-size',CHUNK)):
        if key in cmd:cmd[cmd.index(key)+1]=str(value)
        else:cmd.extend((key,str(value)))
    stream=private/'v3-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256']!=launch['workload_sha256']:raise ValueError('Frozen stream differs')
    dest=folder/arm;dest.mkdir(exist_ok=False);run.write(dest/'launch.json',launch)
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial=arm)
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,(root/'models/v3').resolve(),dest/'server.log',min(end-2700,time.time()+480))
            run.event(folder,'measuring',trial=arm)
            with (dest/'client.log').open('w') as fp:
                argv=[sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                      '--concurrency',str(CONCURRENCY),'--probes','4','--out',str(dest)]
                if arm=='aero':argv.extend(('--reference',str(folder/'native')))
                subprocess.run(argv,stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','aero' if arm=='aero' else 'identity'))
    if not assess(root,arm):raise RuntimeError('V3 high-prefill strict arm gate failed')
    run.write(dest/'done.json',dict(completed=True));run.event(folder,'done',trial=arm)


def assess(root,arm):
    _,source,folder=paths(root);path=folder/arm
    if not (path/'summary.json').is_file():return False
    summary=run.read(path/'summary.json');audit=run.read(path/'audit.json');ranks,rank_ok=evidence(path,'aero' if arm=='aero' else 'identity')
    actual=records(path) if summary.get('completed')==4096 and not summary.get('errors') else []
    complete=bool(len(actual)==4096 and summary.get('valid'))
    same_cap=len(ranks)==8 and all(r['kv_tokens']==CAP for r in ranks)
    old_native=records(source/'prover-identity');old_other=records(source/'prover-repeat')
    prior_exact=round(4096*client.agreement(actual,old_native)) if complete else None
    prior_repeat=round(4096*client.agreement(actual,old_other)) if complete else None
    result=dict(arm=arm,actual_completed=summary.get('completed'),actual_same_requested_capacity=same_cap,
        old_c128_identity_exact=prior_exact,old_c128_repeat_exact=prior_repeat,actual_rank_transaction_proof=rank_ok,
        actual_staging_skips=audit['staging_skips'],actual_searches=audit['searches'],
        observed_requests_per_s=summary.get('requests_per_s'),observed_mean_ttft_ms=summary.get('mean_ttft_ms'),
        observed_p90_ttft_ms=sorted(r['ttft_ms'] for r in actual)[math.ceil(.9*4096)-1] if complete else None)
    if arm=='native':
        serial=probes(path)==probes(source/'prover-identity') and probes(path) is not None
        passed=bool(complete and same_cap and serial and rank_ok and audit['active'] and not audit['commits'] and not audit['eplb_updates'])
        result.update(passed=passed,exact_to_fresh_native=4096 if complete else None,serial_native_exact=serial,actual_online_commits=0)
    else:
        pair_exact=round(4096*client.agreement(actual,records(folder/'native'))) if complete else None
        serial=probes(path)==probes(folder/'native') and probes(path) is not None
        bounds=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
        timed=[c for c in bounds if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
        maps=placement_gate(path)
        passed=bool(complete and same_cap and pair_exact==4096 and serial and rank_ok and timed and maps and not audit['staging_skips'])
        result.update(passed=passed,exact_to_fresh_native=pair_exact,serial_native_exact=serial,
            actual_online_commits=audit['commits'],actual_online_pairs=audit['committed_pairs'],definitely_timed_commits=len(timed),
            definitely_timed_pairs=sum(c[1] for c in timed),actual_persistent_pool_verified=maps,actual_route_samples=audit['sampled_forwards'],
            maximum_active_layers=run.read(path/'persistent-pool-gate.json')['maximum_active_layers'],
            observed_pct_vs_fresh_native=100*(summary['requests_per_s']/run.read(folder/'native/summary.json')['requests_per_s']-1))
    run.write(path/'gate.json',result);return passed


def report(root,out,only_arm=None):
    _,_,folder=paths(root);out.mkdir(parents=True,exist_ok=False)
    rows=[];ranks=[];prefill=[]
    for arm in ('native','aero'):
        if only_arm is not None and arm!=only_arm:continue
        path=folder/arm
        if not (path/'server.log').is_file():continue
        if (path/'summary.json').is_file():assess(root,arm);rows.append(run.read(path/'gate.json'))
        rank_rows,_=evidence(path,'aero' if arm=='aero' else 'identity');ranks.extend(dict(arm=arm,**r) for r in rank_rows)
        prefill.extend(prefill_evidence(path,arm))
        if (path/'active-layer-history.csv').is_file():
            import shutil
            shutil.copyfile(path/'active-layer-history.csv',out/'active-layer-history.csv')
    if rows:
        fields=sorted({k for row in rows for k in row});write_csv(out/'summary.csv',[{k:row.get(k) for k in fields} for row in rows])
    write_csv(out/'rank-evidence.csv',ranks);write_csv(out/'prefill-rank-evidence.csv',prefill)
    run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Actual same-stack legacy V3 C256, global chunk32768, aligned KV target1572864 for '
       'both native canonical=1/original-rank=1 and frozen V310 persistent-eight AERO. The reduced capacity target '
       'reserves space for larger prefill and is a shared experimental condition. Actual pool, prefill sizes and steps '
       'are independently verified. Fresh native output controls are measured at this identical concurrency; prior '
       'C128 reference equality is reported separately. Strict AERO validity requires timed actual all-rank commits, '
       'active mapping within the frozen physical pool, exact paired native outputs/probes and zero skips. '
       'The original V310 fixed cohort independently verified migration bytes; the formal timing run uses '
       'the same runtime with byte-audit disabled and checks actual rank transactions and committed maps.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','native','aero','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--until');p.add_argument('--arm',choices=('native','aero'));a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare(a.root)
    elif a.action=='report':report(a.root,a.out,a.arm)
    else:
        def interrupted(*_):raise TimeoutError('V3 high-prefill interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,a.action,run.deadline(a.until))
