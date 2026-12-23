"""Short native Flash identity/frozen profile using the existing /start_profile endpoint."""
import argparse
import asyncio
import gzip
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import time
from urllib.request import Request

import client
import engine
import modern
from model_flash_long_window import capacity
import run

CAP=180000000


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v41flash-fixed-cohort-13',private/'v41flash-native-profiler-pair-02'


def prepare(root):
    private,source,folder=paths(root);static=private/'v41flash-static-fit-no-replica-01'
    if not run.read(static/'static/gate.json')['passed']:raise ValueError('Prior actual static fit gate missing')
    folder.mkdir(exist_ok=False);proof=run.read(static/'manifest.json')['fit_layout_proof']
    run.write(folder/'manifest.json',dict(native_source_launch_sha256=run.sha(source/'prover-identity/launch.json'),
        existing_static_runtime=True,static_map_sha256=proof['expected_mapping_sha256'],actual_fit_proof=proof,
        warmup_requests=128,main_requests=1024,serial_requests=24,concurrency=128,requested_full_token_cap=CAP,
        actual_profile_num_steps=12,profile_activities=['CPU','GPU'],profile_detailed_annotations=True,
        model_source_changed=False,online_aero=False,online_eplb=False,admin_auth_configured=True))


def execute(root,arm,end):
    private,source,folder=paths(root);static=private/'v41flash-static-fit-no-replica-01'
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    if arm=='static' and not run.read(folder/'identity/gate.json')['passed']:raise ValueError('Fresh native profiler gate missing')
    launch=run.read(source/'prover-identity/launch.json');cmd,flags=launch['argv'],launch['flags']
    flags['PYTHONPATH']=str(static/'runtime')
    if any(flags.get(k)!='0' for k in ('B300_MODERN_AERO','AERO_CANONICAL_MOE_SUM','AERO_NATIVE_RANK_REDUCE')):
        raise ValueError('Expected actual native original-combine source')
    overrides={'--max-total-tokens':str(CAP)}
    if arm=='static':overrides['--init-expert-location']=str(static/'frozen-fit-layout.json')
    for key,value in overrides.items():
        if key in cmd:cmd[cmd.index(key)+1]=value
        else:cmd.extend((key,value))
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl';jobs,config=client.prepare(stream)
    if config['workload_sha256']!=launch['workload_sha256']:raise ValueError('Frozen reference differs')
    dest=folder/arm;dest.mkdir(exist_ok=False);traces=dest/'traces';traces.mkdir();run.write(dest/'launch.json',launch)
    flags['SGLANG_ADMIN_API_KEY']=secrets.token_urlsafe(32)
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";http=run.build_opener(run.ProxyHandler({}));run.event(folder,'starting',trial=arm)
    def control(name,body):
        headers={'Content-Type':'application/json'}
        if flags.get('SGLANG_ADMIN_API_KEY'):headers['Authorization']='Bearer '+flags['SGLANG_ADMIN_API_KEY']
        request=Request(url+'/'+name,data=json.dumps(body).encode(),headers=headers,method='POST')
        with http.open(request,timeout=90) as response:return response.status
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),dest/'server.log')
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:128],128,1,120));run.write(dest/'warmup-requests.json',rows)
            payload=dict(output_dir=str(traces),num_steps=12,activities=['CPU','GPU'],profile_by_stage=False,with_stack=False,
                record_shapes=True,detailed_annotations=True,profile_id=f'flash-native-{arm}',merge_profiles=False)
            if control('start_profile',payload)!=200:raise RuntimeError('Actual native start_profile rejected')
            run.event(folder,'profiling',trial=arm)
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[128:1152],128,1,120))
            run.write(dest/'main-requests.json',rows);run.write(dest/'main-timing.json',timing)
            if len(list(traces.glob('*.trace.json.gz')))<8:
                try:control('stop_profile',{})
                except OSError:pass
            limit=min(end-2700,time.time()+60)
            while len(list(traces.glob('*.trace.json.gz')))<8 and time.time()<limit:time.sleep(2)
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:24],1,1,120));run.write(dest/'serial-requests.json',rows)
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','static' if arm=='static' else 'identity'))
    if not assess(root,arm):raise RuntimeError('Actual native profiler output/map/pool/trace gate failed')
    run.event(folder,'done',trial=arm)


def assess(root,arm):
    _,source,folder=paths(root);dest=folder/arm
    if not (dest/'main-requests.json').is_file():return False
    main=run.read(dest/'main-requests.json');warmup=run.read(dest/'warmup-requests.json');serial=run.read(dest/'serial-requests.json')
    exact=[]
    for name in ('identity','repeat'):
        ref=[json.loads(line) for line in (source/f'prover-{name}/requests.jsonl').open()]
        matches=[]
        for actual,expected in ((warmup,ref[:128]),(main,ref[128:1152]),(serial,ref[:24])):
            matches.append(round(len(expected)*client.agreement(actual,expected)) if len(actual)==len(expected) and not any('error' in r for r in actual) else None)
        exact.append(matches)
    audit=run.read(dest/'audit.json');seen={};args='';ready=False
    for line in (dest/'server.log').open(errors='replace'):
        if 'server_args=' in line and not args:args=line
        ready|='The server is fired up and ready to roll!' in line
        if m:=re.search(r'\[B300\] static map verified rank=(\d+) sha=([a-f0-9]{64})',line):seen[int(m[1])]=m[2]
    initial=bool(re.search(r"'init_expert_location': 'trivial'",args)) and not seen if arm=='identity' else (set(seen)==set(range(8)) and set(seen.values())=={run.read(folder/'manifest.json')['static_map_sha256']})
    native=bool(re.search(r"'enable_eplb': False",args) and re.search(r"'ep_num_redundant_experts': 0\b",args) and ready and not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates')))
    pool=capacity(dest,'static' if arm=='static' else 'identity');same=pool is not None
    if arm=='static':same=same and pool==capacity(folder/'identity','identity')
    traces=list((dest/'traces').glob('*.trace.json.gz'));ranks=set()
    for trace in traces:
        if m:=re.search(r'EP-(\d+)',trace.name):ranks.add(int(m[1]))
    coverage=len(traces)==8 and ranks==set(range(8)) and all(p.stat().st_size>0 for p in traces)
    actual_steps=0;actual_kernels=0
    if coverage:
        for trace in traces:
            with gzip.open(trace,'rt') as fp:events=json.load(fp)['traceEvents']
            steps=sum(e.get('ph')=='X' and e.get('cat')=='user_annotation' and e.get('name','').startswith('step[') and 'forward_id=' in e.get('name','') for e in events)
            kernels=sum(e.get('cat')=='kernel' and e.get('ph')=='X' for e in events)
            coverage=coverage and steps>0 and kernels>0;actual_steps+=steps;actual_kernels+=kernels
    passed=bool(exact==[[128,1024,24],[128,1024,24]] and initial and native and same and coverage)
    run.write(dest/'gate.json',dict(passed=passed,actual_exact_warmup_main_serial=exact,actual_initial_map_verified=initial,actual_native_no_updates=native,
        actual_capacity_complete=same,actual_trace_count=len(traces),actual_trace_ranks=sorted(ranks),actual_trace_bytes=sum(p.stat().st_size for p in traces),
        actual_annotated_steps=actual_steps,actual_gpu_kernel_events=actual_kernels))
    return passed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','identity','static'));p.add_argument('--root',type=Path,required=True);p.add_argument('--until');a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare(a.root)
    else:
        def interrupted(*_):raise TimeoutError('Native profiler interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,a.action,run.deadline(a.until))
