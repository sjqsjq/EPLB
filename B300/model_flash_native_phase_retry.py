"""Reuse the warmed phase runtime for short native identity and frozen-map diagnostics."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

import client
import engine
import modern
import model_flash_native_phase_audit as phase
from model_flash_long_window import capacity
import run


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v41flash-fixed-cohort-13/prover-identity',private/'v41flash-native-phase-audit-02'


def prepare(root):
    private,source,folder=paths(root)
    previous=private/'v41flash-native-phase-audit-01';runtime=previous/'runtime'
    static=private/'v41flash-static-fit-no-replica-01'
    if not run.read(static/'static/gate.json')['passed']:raise ValueError('Prior frozen exact native gate missing')
    if any((previous/'phases').glob('rank-*.json')):raise ValueError('Prior phase already captured')
    manifest=run.read(previous/'manifest.json')
    for name,relative in {'deepseek_v4.py':'models/deepseek_v4.py','deepseek_v2.py':'models/deepseek_v2.py',
        'deepep.py':'layers/moe/token_dispatcher/deepep.py','flash_native_phase_hooks.py':'managers/pb_oeplb/flash_native_phase_hooks.py'}.items():
        if run.sha(runtime/'sglang/srt'/relative)!=manifest['source_patches'][name]:raise ValueError('Warmed runtime source changed')
    folder.mkdir(exist_ok=False)
    location=runtime/'sglang/srt/eplb/expert_location.py';verified=static/'runtime/sglang/srt/eplb/expert_location.py'
    shutil.copyfile(location,folder/'original-expert-location.py')
    # Reuse the exact verified static-map initialization hook, without changing
    # any warmed model, dispatcher, kernel or phase hook source.
    text=verified.read_text();compile(text,str(location),'exec');shutil.copyfile(verified,location)
    manifest.update(reused_failed_runtime=True,prior_startup_failure=True,source_identity_launch_sha256=run.sha(source/'launch.json'),
       static_init_source_sha256=run.sha(location),prior_static_map_sha256=run.read(static/'manifest.json')['fit_layout_proof']['expected_mapping_sha256'],
       main_requests=1024,serial_requests=24)
    run.write(folder/'manifest.json',manifest)


def execute(root,arm,end):
    private,source,folder=paths(root);runtime=private/'v41flash-native-phase-audit-01/runtime'
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    if arm=='static' and not run.read(folder/'identity/gate.json')['passed']:raise ValueError('Fresh identity gate failed')
    dest=folder/arm;dest.mkdir(exist_ok=False);data=dest/'phases';data.mkdir()
    launch=run.read(source/'launch.json');cmd,flags=launch['argv'],launch['flags']
    flags.update(PYTHONPATH=str(runtime),B300_FLASH_PHASE_DIR=str(data))
    if arm=='static':
        mapping=private/'v41flash-static-fit-no-replica-01/frozen-fit-layout.json'
        if '--init-expert-location' in cmd:cmd[cmd.index('--init-expert-location')+1]=str(mapping)
        else:cmd.extend(('--init-expert-location',str(mapping)))
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl';jobs,config=client.prepare(stream)
    if config['workload_sha256']!=launch['workload_sha256']:raise ValueError('Frozen source differs')
    run.write(dest/'launch.json',launch);run.write(dest/'manifest.json',run.read(folder/'manifest.json'))
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial=arm)
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),dest/'server.log')
            (data/'measure').touch();run.event(folder,'measuring',trial=arm)
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:1024],128,1,120));run.write(dest/'main-requests.json',rows);run.write(dest/'main-timing.json',timing)
            (data/'measure').unlink();rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:24],1,1,120));run.write(dest/'serial-requests.json',rows);run.write(dest/'serial-timing.json',timing)
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','identity'))
    if not assess(root,arm):raise RuntimeError('Phase output/capacity/map gate failed')
    run.event(folder,'done',trial=arm)


def assess(root,arm):
    private,source,folder=paths(root);dest=folder/arm
    if not (dest/'main-requests.json').is_file():return False
    main=run.read(dest/'main-requests.json');serial=run.read(dest/'serial-requests.json');other=source.parent/'prover-repeat'
    references=[source,other];output=[];serial_exact=[]
    for ref in references:
        rows=[json.loads(line) for line in (ref/'requests.jsonl').open()]
        output.append(round(1024*client.agreement(main,rows[:1024])) if len(main)==1024 and not any('error' in r for r in main) else None)
        serial_exact.append(round(24*client.agreement(serial,rows[:24])) if len(serial)==24 and not any('error' in r for r in serial) else None)
    audit=run.read(dest/'audit.json');assertions={}
    for line in (dest/'server.log').open(errors='replace'):
        if m:=re.search(r'\[B300\] static map verified rank=(\d+) sha=([a-f0-9]{64})',line):assertions[int(m[1])]=m[2]
    actual_map=(set(assertions)==set(range(8)) and set(assertions.values())=={run.read(folder/'manifest.json')['prior_static_map_sha256']}) if arm=='static' else not assertions
    same=capacity(dest,'identity') is not None and capacity(dest,'identity')==capacity(source,'identity')
    if arm=='static':same=same and capacity(dest,'identity')==capacity(folder/'identity','identity')
    captured=len(list((dest/'phases').glob('rank-*.json')))==8
    passed=bool(output==[1024,1024] and serial_exact==[24,24] and actual_map and same and captured and not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates')))
    run.write(dest/'gate.json',dict(passed=passed,actual_native_outputs=output,actual_serial_outputs=serial_exact,actual_initial_map_verified=actual_map,actual_same_pool=same,actual_phase_eight_rank_files=captured,actual_online_updates=audit['commits']+audit['eplb_updates']))
    return passed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','identity','static'));p.add_argument('--root',type=Path,required=True);p.add_argument('--until');a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare(a.root)
    else:
        def interrupted(*_):raise TimeoutError('Phase retry interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,a.action,run.deadline(a.until))
