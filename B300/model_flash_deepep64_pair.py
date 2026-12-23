"""Actual native versus online Flash20 with a common validated DeepEP channel configuration."""
import argparse
import ast
import csv
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import client
import engine
import modern
from model_commit_progress import commit_bounds
from model_flash_layout_count_policy import count_gate
from model_flash_long_window import capacity
from model_flash_native_concurrency import prefill_evidence
from model_formal_arm_report import evidence,write_csv
import patch_active_layer_history as history
import run
from v3_dual_canonical import probes

CAP=180000000
SESSION='01'


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v41flash-fixed-cohort-20',private/f'v41flash-native-deepep64-c128-{SESSION}'


def prepare(root,screen):
    _,prior,folder=paths(root);micro=run.read(screen/'manifest.json')
    rows=list(csv.DictReader((screen/'summary.csv').open()))
    if len(rows)!=9 or any(r['all_actual_outputs_exact']!='True' or r['actual_timed_combines_exact']!='True' for r in rows):
        raise ValueError('Actual synthetic backend exact evidence missing')
    if not run.read(prior/'prover-aero/layout-count-gate.json')['passed']:raise ValueError('Actual Flash20 strict evidence missing')
    fields=('num_sms','num_max_nvl_chunked_send_tokens','num_max_nvl_chunked_recv_tokens','num_max_rdma_chunked_send_tokens','num_max_rdma_chunked_recv_tokens')
    config={name:dict(zip(fields,values)) for name,values in zip(('normal_dispatch','normal_combine'),micro['configs']['sm100_64'])}
    folder.mkdir(exist_ok=False);run.write(folder/'deepep-config.json',config)
    run.write(folder/'manifest.json',dict(model='v41flash',domain='prover',concurrency=128,requests=4096,
        config=config,requested_full_token_cap=CAP,actual_micro_manifest_sha256=run.sha(screen/'manifest.json'),
        actual_prior_aero_launch_sha256=run.sha(prior/'prover-aero/launch.json'),actual_prior_native_launch_sha256=run.sha(prior/'prover-identity/launch.json'),
        frozen_policy='Flash20 native combine, 32/16 stride2, original budget, exact layout-count reuse',same_runtime=True))


def execute(root,arm,end):
    private,prior,folder=paths(root)
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    if arm=='aero' and not (folder/'identity/done.json').is_file():raise ValueError('New actual native gate required')
    launch=run.read(prior/f'prover-{arm}'/'launch.json');cmd,flags=launch['argv'],launch['flags']
    flags['PYTHONPATH']=str(prior/'formal-runtime')
    for key,value in (('--deepep-config',str(folder/'deepep-config.json')),('--max-total-tokens',str(CAP))):
        if key in cmd:cmd[cmd.index(key)+1]=value
        else:cmd.extend((key,value))
    if arm=='aero':flags['AERO_DEEPEP_LAYOUT_COUNT']='1'
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256']!=launch['workload_sha256']:raise ValueError('Original workload differs')
    dest=folder/arm;dest.mkdir(exist_ok=False);run.write(dest/'launch.json',launch)
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial=arm)
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),dest/'server.log');run.event(folder,'measuring',trial=arm)
            args=[sys.executable,str(run.HERE/'client.py'),'--url',url,'--requests',str(stream),'--concurrency','128','--probes','4','--out',str(dest)]
            if arm=='aero':args.extend(('--reference',str(folder/'identity')))
            with (dest/'client.log').open('wb') as fp:subprocess.run(args,stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','aero' if arm=='aero' else 'identity'))
    if not assess(root,arm):raise RuntimeError('Actual tuned native/AERO strict gate failed')
    run.write(dest/'done.json',dict(completed=True));run.event(folder,'done',trial=arm)


def records(path):return [json.loads(line) for line in (path/'requests.jsonl').open()]


def assess(root,arm):
    _,prior,folder=paths(root);dest=folder/arm
    if not (dest/'summary.json').is_file():return False
    summary=run.read(dest/'summary.json');audit=run.read(dest/'audit.json');ranks,rank_ok=evidence(dest,'aero' if arm=='aero' else 'identity')
    config=run.read(folder/'deepep-config.json');observed_configs=[];ready=False;args=''
    for line in (dest/'server.log').open(errors='replace'):
        if 'Use DeepEP Config: ' in line:observed_configs.append(ast.literal_eval(line.split('Use DeepEP Config: ',1)[1].strip()))
        if 'server_args=' in line and not args:args=line
        ready|='The server is fired up and ready to roll!' in line
    actual_config=bool(observed_configs and all(c==config for c in observed_configs))
    actual_pool=capacity(dest,'aero' if arm=='aero' else 'identity')
    complete=summary.get('valid') and summary.get('completed')==4096 and not summary.get('errors')
    actual=records(dest) if complete else [];refs=[prior/'prover-identity',prior/'prover-repeat']
    exact=[round(4096*client.agreement(actual,records(ref))) for ref in refs] if complete else []
    serial=probes(dest) is not None and all(probes(dest)==probes(ref) for ref in refs)
    common=bool(complete and exact==[4096,4096] and serial and rank_ok and ready and actual_config and actual_pool is not None)
    result=dict(arm=arm,actual_completed=summary.get('completed'),actual_deepep_config_verified=actual_config,actual_capacity_complete=actual_pool is not None,
        exact_to_old_native_identity=exact[0] if exact else None,exact_to_old_native_repeat=exact[1] if exact else None,actual_serial_exact=serial,
        actual_rank_transaction_proof=rank_ok,observed_req_s=summary.get('requests_per_s'),observed_mean_ttft_ms=summary.get('mean_ttft_ms'),
        observed_p90_ttft_ms=sorted(r['ttft_ms'] for r in actual)[math.ceil(.9*4096)-1] if complete else None)
    if arm=='identity':
        native=bool(re.search(r"'enable_eplb': False",args) and re.search(r"'ep_num_redundant_experts': 0\b",args)
            and re.search(r"'init_expert_location': 'trivial'",args) and not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates')))
        passed=common and native;result.update(passed=passed,actual_native_no_updates=native,actual_online_commits=0)
    else:
        fresh=folder/'identity';paired=round(4096*client.agreement(actual,records(fresh))) if complete else None
        fresh_serial=probes(dest)==probes(fresh) and probes(dest) is not None
        same=actual_pool is not None and actual_pool==capacity(fresh,'identity')
        bounds=commit_bounds(dest/'server.log',summary['start_unix_ns']/1e9)
        timed=[c for c in bounds if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
        maps,_=history.audit(dest,set(range(40)));counts,info=count_gate(dest)
        passed=bool(common and paired==4096 and fresh_serial and same and timed and maps and counts and not audit['staging_skips'])
        result.update(passed=passed,actual_fresh_native_exact=paired,actual_fresh_native_serial_exact=fresh_serial,actual_same_fresh_native_capacity=same,
            actual_online_commits=audit['commits'],actual_online_pairs=audit['committed_pairs'],actual_route_samples=audit['sampled_forwards'],
            actual_staging_skips=audit['staging_skips'],definitely_timed_commits=len(timed),definitely_timed_pairs=sum(c[1] for c in timed),
            actual_maps_verified=maps,observed_pct_vs_fresh_native=100*(summary['requests_per_s']/run.read(fresh/'summary.json')['requests_per_s']-1),**info)
    run.write(dest/'gate.json',result);return passed


def report(root,out,only=None):
    _,_,folder=paths(root);out.mkdir(parents=True,exist_ok=False);rows=[];rank_rows=[];prefill=[]
    for arm in ('identity','aero'):
        if only and arm!=only:continue
        dest=folder/arm
        if not (dest/'server.log').exists():continue
        if (dest/'summary.json').exists():assess(root,arm);rows.append(run.read(dest/'gate.json'))
        ranks,_=evidence(dest,'aero' if arm=='aero' else 'identity');rank_rows.extend(dict(arm=arm,**r) for r in ranks);prefill.extend(prefill_evidence(dest,arm))
        if (dest/'active-layer-history.csv').exists():
            import shutil
            shutil.copyfile(dest/'active-layer-history.csv',out/'active-layer-history.csv')
    if rows:
        fields=sorted({k for r in rows for k in r});write_csv(out/'summary.csv',[{k:r.get(k) for k in fields} for r in rows])
    write_csv(out/'rank-evidence.csv',rank_rows);write_csv(out/'prefill-rank-evidence.csv',prefill);run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Actual same-runtime Flash20 native and AERO, independent new native reference at C128. '
        'The common DeepEP config was selected by earlier exact synthetic communication screening, and an explicit identical FULL target '
        'below the previously measured pool is used to seek actual capacity equality. Actual parsed config and per-rank pools are verified. '
        'The original AERO policy, native combine and exact layout count reuse are unchanged; all ordered outputs and serial probes must match '
        'both previous native controls and the fresh native. Online validity requires actual timed all-rank transactions, verified maps, '
        'zero skips and actual route/count evidence. Only the fresh same-config native is a direct throughput reference.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','identity','aero','report'));p.add_argument('--root',type=Path,required=True);p.add_argument('--screen',type=Path);p.add_argument('--out',type=Path);p.add_argument('--arm',choices=('identity','aero'));p.add_argument('--until');p.add_argument('--session',choices=('01','02','03'),default='01');a=p.parse_args();os.umask(0o077);SESSION=a.session
    if a.action=='prepare':prepare(a.root,a.screen)
    elif a.action=='report':report(a.root,a.out,a.arm)
    else:
        def interrupted(*_):raise TimeoutError('DeepEP64 pair interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,a.action,run.deadline(a.until))
