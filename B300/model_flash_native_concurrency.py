"""Paired native Flash20 Prover service at C256 on the frozen workload and policy."""
import argparse
import json
import datetime as dt
import math
import re
import os
from pathlib import Path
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
from model_formal_arm_report import evidence,write_csv
import patch_active_layer_history as history
import run
from v3_dual_canonical import probes


SESSION='02'
CHUNK_OVERRIDE=None


def paths(root):
    private=(root/'private').resolve()
    name=f'v41flash-native-c256-chunk{CHUNK_OVERRIDE}-01' if CHUNK_OVERRIDE else f'v41flash-native-c256-{SESSION}'
    return private,private/'v41flash-fixed-cohort-20',private/name


def prepare(root):
    _,previous,folder=paths(root)
    if not run.read(previous/'prover-aero/layout-count-gate.json')['passed']:
        raise ValueError('Missing actual native Flash20 strict gate')
    folder.mkdir(exist_ok=False)
    run.write(folder/'manifest.json',dict(model='v41flash',domain='prover',concurrency=256,requests=4096,
        frozen_policy='v41flash-fixed-cohort-20',native_combine=True,chunked_prefill_size_override=CHUNK_OVERRIDE,source_aero_launch_sha256=run.sha(previous/'prover-aero/launch.json'),
        source_identity_launch_sha256=run.sha(previous/'prover-identity/launch.json'),
        same_isolated_runtime=True,source_c128_capacity=capacity(previous/'prover-aero','aero')))


def execute(root,arm,end):
    private,previous,folder=paths(root)
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    if arm=='aero' and not (folder/'identity/done.json').is_file():
        raise ValueError('Actual C256 native reference must complete first')
    if arm=='aero' and not run.read(folder/'identity/gate.json')['passed']:
        raise ValueError('Actual C256 native control gate failed')
    source=previous/f'prover-{arm}'
    launch=run.read(source/'launch.json');cmd,flags=launch['argv'],launch['flags']
    flags['PYTHONPATH']=str(previous/'formal-runtime')
    if CHUNK_OVERRIDE is not None:
        cmd[cmd.index('--chunked-prefill-size')+1]=str(CHUNK_OVERRIDE)
    if arm=='aero':flags['AERO_DEEPEP_LAYOUT_COUNT']='1'
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256']!=launch['workload_sha256']:
        raise ValueError('Original frozen workload differs')
    ref=previous/'prover-identity' if arm=='identity' else folder/'identity'
    dest=folder/arm;dest.mkdir(exist_ok=False);run.write(dest/'launch.json',launch)
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial=arm)
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),dest/'server.log')
            run.event(folder,'measuring',trial=arm)
            with (dest/'client.log').open('w') as fp:
                client_cmd=[sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                            '--concurrency','256','--probes','4','--out',str(dest)]
                # The baseline must run independently at the new concurrency. Cross-concurrency
                # output equality is assessed offline, not through the client's same-config gate.
                if arm=='aero':client_cmd.extend(('--reference',str(ref)))
                subprocess.run(client_cmd,stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','aero' if arm=='aero' else 'identity'))
    if not assess(root,arm):raise RuntimeError('C256 strict arm gate failed')
    run.write(dest/'done.json',dict(completed=True));run.event(folder,'done',trial=arm)


def records(path):return [json.loads(line) for line in (path/'requests.jsonl').open()]


def assess(root,arm):
    _,previous,folder=paths(root);path=folder/arm
    if not (path/'summary.json').is_file():return False
    summary=run.read(path/'summary.json');audit=run.read(path/'audit.json');ranks,rank_proof=evidence(path,'aero' if arm=='aero' else 'identity')
    complete=summary.get('completed')==4096 and not summary.get('errors') and summary.get('valid')
    actual=records(path) if complete else []
    old=records(previous/'prover-identity')
    exact_old=round(4096*client.agreement(actual,old)) if complete else None
    native=folder/'identity'
    actual_pool=capacity(path,'aero' if arm=='aero' else 'identity')
    p90=sorted(r['ttft_ms'] for r in actual)[math.ceil(.9*4096)-1] if complete else None
    result=dict(arm=arm,actual_completed=summary.get('completed'),observed_requests_per_s=summary.get('requests_per_s'),
        observed_mean_ttft_ms=summary.get('mean_ttft_ms'),observed_p90_ttft_ms=p90,
        actual_capacity_complete=actual_pool is not None,actual_c128_identity_exact=exact_old,actual_native_rank_proof=rank_proof)
    if arm=='identity':
        inherited=probes(path)==probes(previous/'prover-identity') and probes(path) is not None
        launch=run.read(path/'launch.json')
        server_args=next((line for line in (path/'server.log').open(errors='replace') if 'server_args=' in line),'')
        native_confirmed=bool(launch['flags'].get('B300_MODERN_AERO')=='0'
              and re.search(r"'enable_eplb': False",server_args)
              and re.search(r"'ep_num_redundant_experts': 0\b",server_args)
              and re.search(r"'init_expert_location': 'trivial'",server_args)
              and any('The server is fired up and ready to roll!' in line for line in (path/'server.log').open(errors='replace'))
              and not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates')))
        passed=bool(complete and inherited and rank_proof and actual_pool is not None and native_confirmed)
        result.update(exact_to_c256_native=4096 if complete else None,serial_native_exact=inherited,actual_commits=audit['commits'],
                      actual_modern_native_startup_and_zero_updates=native_confirmed,passed=passed)
    else:
        native_records=records(native);exact=round(4096*client.agreement(actual,native_records)) if complete else None
        serial=probes(path)==probes(native) and probes(path) is not None
        same=actual_pool is not None and actual_pool==capacity(native,'identity')
        bounds=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
        timed=[c for c in bounds if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
        maps,_=history.audit(path,set(range(40)));counts,info=count_gate(path)
        passed=bool(complete and exact==4096 and serial and same and rank_proof and timed and maps and counts and not audit['staging_skips'])
        result.update(passed=passed,exact_to_c256_native=exact,serial_native_exact=serial,actual_same_c256_native_pool=same,
                 actual_commits=audit['commits'],actual_pairs=audit['committed_pairs'],definitely_timed_commits=len(timed),
                 definitely_timed_pairs=sum(c[1] for c in timed),actual_maps_verified=maps,actual_route_samples=audit['sampled_forwards'],**info)
    run.write(path/'gate.json',result)
    return passed


def prefill_evidence(path,arm):
    summary=run.read(path/'summary.json') if (path/'summary.json').is_file() else {}
    start=summary.get('start_unix_ns');duration=summary.get('duration_s')
    ranks={r:[] for r in range(8)}
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        match=re.search(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+)',line)
        stamp=re.match(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})',line)
        if rank and match and stamp:
            t=dt.datetime.strptime(stamp[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc).timestamp()
            timed=start is not None and duration is not None and t-start/1e9>=0 and t-start/1e9+1<=duration
            ranks[int(rank[1])].append((int(match[1]),int(match[2]),timed))
    rows=[]
    for rank,steps in ranks.items():
        timed=[s for s in steps if s[2]];seq=sorted(s[0] for s in timed)
        rows.append(dict(arm=arm,rank=rank,all_logged_prefill_steps=len(steps),definitely_timed_prefill_steps=len(timed),
            definitely_timed_new_sequences=sum(s[0] for s in timed),definitely_timed_new_tokens=sum(s[1] for s in timed),
            mean_sequences_per_timed_step=sum(seq)/len(seq) if seq else None,
            p90_sequences_per_timed_step=seq[math.ceil(.9*len(seq))-1] if seq else None,
            max_sequences_per_timed_step=max(seq) if seq else None))
    return rows


def report(root,out,arm=None):
    _,previous,folder=paths(root);out.mkdir(parents=True,exist_ok=False)
    rows=[];ranks=[];prefill=[]
    for name in ('identity','aero'):
        path=folder/name
        if not (path/'server.log').is_file():continue
        assess(root,name)
        if (path/'gate.json').is_file():rows.append(run.read(path/'gate.json'))
        rank_rows,_=evidence(path,'aero' if name=='aero' else 'identity');ranks.extend(dict(arm=name,**r) for r in rank_rows)
        prefill.extend(prefill_evidence(path,name))
        for file in ('active-layer-history.csv','layout-count-runtime.csv'):
            if (path/file).is_file():
                import shutil
                shutil.copyfile(path/file,out/f'{name}-{file}')
    fields={key for row in rows for key in row}
    if not rows:
        run.write(out/'failure.json',dict(actual_formal_outputs=None,strict_gate=False,reason='client rejected reference with different concurrency before formal measurement'))
    if rows:write_csv(out/'summary.csv',[{key:row.get(key) for key in sorted(fields)} for row in rows])
    write_csv(out/'rank-evidence.csv',ranks)
    write_csv(out/'prefill-rank-evidence.csv',prefill)
    run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Actual C256 native DeepEP Identity and frozen Flash20 AERO under the same isolated runtime, '
        'same 4096 Prover prompts and unchanged 32-step stride2 native policy. The freshly measured C256 native control '
        'provides the paired output and actual capacity reference. C128 output equality is also reported independently; '
        'different concurrency may change native batching. Strict online validation requires actual timed all-rank '
        'transactions, exact ordered C256 native output and serial probes, same capacity, zero skips and real mapping '
        'and count reuse evidence. Any explicit chunk override is applied identically to both arms and recorded in the manifest. Prefill step and batch metrics are actual per-rank log records; definite timed steps exclude one-second boundary ambiguity. Client concurrency does not establish realized GPU load.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','identity','aero','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--until');p.add_argument('--session',choices=('01','02'),default='02');p.add_argument('--chunked-prefill',type=int,choices=(32768,65536));a=p.parse_args();os.umask(0o077);SESSION=a.session;CHUNK_OVERRIDE=a.chunked_prefill
    if a.action=='prepare':prepare(a.root)
    elif a.action=='report':report(a.root,a.out)
    else:
        def interrupted(*_):raise TimeoutError('Native concurrency arm interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,a.action,run.deadline(a.until))
