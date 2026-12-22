"""Capture actual native single-domain routes for independent static calibration."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import Request

import numpy as np

import engine
import modern
import modern_pilot
import run
from convert_native_routes import convert
from model_independent_calibration import prepare
from models import MODELS, check_model
from model_replay_costs import actual_counts, metrics, payload_sizes, BUDGETS, FIT
from replay_routes import build_swap_plan


def capture(root,mid,end,port):
    private=(root/'private').resolve();folder=private/f'{mid}-independent-calibration-01'
    model=(root/'models'/mid).resolve();index=check_model(model,mid)
    pending=[]
    for domain in ('prover','book'):
        profile=folder/f'{domain}-profile.json';metadata=profile.with_suffix('.metadata.json')
        if profile.exists():
            if not metadata.exists():raise ValueError('Preserve incomplete calibration profile')
            info=run.read(metadata)
            if info.get('disjoint_from_test') is not True or info.get('profile_sha256')!=run.sha(profile):
                raise ValueError('Independent calibration profile proof differs')
        else:pending.append(domain)
    if not pending:return
    for domain in pending:
        prepare(root,mid,domain)
        if (folder/domain).exists():raise FileExistsError('Preserve an earlier incomplete capture')
    capture_folder=folder/'native-capture'
    capture_folder.mkdir(exist_ok=False);dump_dir=capture_folder/'recorder';dump_dir.mkdir()
    if mid=='v3':
        cmd,env=engine.build(str(model),'identity',8,port,mid)
        runtime=root/'runtime/v3-capture-python';version='0.5.6.post2'
        key=None
    else:
        cmd=modern_pilot.command(mid,model,port);env=modern_pilot.flags('identity',mid)
        runtime=root/'runtime/modern-capture';version='1.0.1';key=secrets.token_urlsafe(32)
        env['SGLANG_ADMIN_API_KEY']=key
    cmd+=['--expert-distribution-recorder-mode','per_pass']
    env.update(PYTHONPATH=str(runtime),SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=str(dump_dir),
               AERO_CANONICAL_MOE_SUM='0',AERO_VIRTUAL_RANK_SUM='0',AERO_NATIVE_RANK_REDUCE='0')
    run.write(capture_folder/'manifest.json',dict(model=mid,model_revision=index['revision'],index_sha256=index['index_sha256'],
              runtime_version=version,recorder_sha256=run.sha(runtime/'sglang/srt/eplb/expert_distribution.py')))
    url=f'http://127.0.0.1:{port}';http=run.build_opener(run.ProxyHandler({}))
    def control(action):
        headers={'Authorization':f'Bearer {key}'} if key else {}
        request=Request(url+'/'+action+'_expert_distribution_record',data=b'',headers=headers,method='POST')
        with http.open(request,timeout=90) as response:
            if response.status!=200:raise RuntimeError('Native recorder control failed')
    run.event(folder,'starting',trial='independent-calibration')
    with (capture_folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**env),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            limit=min(end-2700,time.time()+600)
            if mid=='v3':run.ready(proc,url,model,capture_folder/'server.log',limit)
            else:modern.ready(proc,url,model,limit,capture_folder/'server.log')
            for domain in pending:
                dest=folder/domain;dest.mkdir();work=dest/'workload';work.mkdir()
                stream=folder/f'{domain}-512-1024-1.jsonl';meta=run.read(stream.with_suffix('.metadata.json'))
                # Recheck the full disjoint request proof immediately before recording.
                prepare(root,mid,domain)
                control('start');run.event(folder,'capturing',trial=domain)
                with (work/'client.log').open('w') as fp:
                    subprocess.run([sys.executable,str(run.HERE/'client.py'),'--url',url,'--requests',str(stream),
                                    '--concurrency','128','--probes','0','--out',str(work)],check=True,stdout=fp,
                                   stderr=subprocess.STDOUT,timeout=min(600,max(1,end-2700-time.time())))
                control('stop');control('dump')
                dumps=list(dump_dir.glob('*.pt'))
                if len(dumps)!=8:raise ValueError('Missing actual rank recorder dumps')
                rec=dest/'recorder';rec.mkdir()
                for path in dumps:shutil.move(str(path),rec/path.name)
                stats=convert(sorted(rec.glob('*.pt')),dest/'routes.jsonl',mid,f'{mid}-local064-calibration-{domain}',
                              index['revision'],version,[])
                if stats['tokens']!=512*1024 or run.read(work/'summary.json')['completed']!=512:
                    raise ValueError('Native capture did not cover all distinct frozen calibration requests')
                spec=MODELS[mid];counts=np.zeros((spec.layers,spec.experts),dtype=np.int64)
                with (dest/'routes.jsonl').open() as fp:
                    next(fp)
                    for row in map(json.loads,fp):counts[spec.dense_layers:]+=np.asarray(row['counts'])
                if np.any(counts[spec.dense_layers:].sum(axis=1)!=stats['tokens']*spec.top_k):
                    raise ValueError('Invalid native calibration layer count')
                profile=folder/f'{domain}-profile.json';run.write(profile,dict(logical_count=counts.tolist()))
                run.write(profile.with_suffix('.metadata.json'),dict(meta,actual_native_forward_count=stats['forwards'],
                          actual_native_input_tokens=stats['tokens'],omitted_non_prefill=stats['omitted_forwards'],
                          trace_sha256=run.sha(dest/'routes.jsonl'),profile_sha256=run.sha(profile),model_revision=index['revision']))
                run.event(folder,'checked',trial=domain,forwards=stats['forwards'],tokens=stats['tokens'])
        finally:
            run.stop(proc)


def replay(root,mid,out):
    import csv
    private=(root/'private').resolve();folder=private/f'{mid}-independent-calibration-01';rows=[]
    sizes=payload_sizes((root/'models'/mid).resolve());spec=MODELS[mid]
    out.mkdir(parents=True,exist_ok=True)
    for domain in ('prover','book'):
        profile=folder/f'{domain}-profile.json'
        if not profile.exists():continue
        meta=run.read(profile.with_suffix('.metadata.json'))
        run.write(out/f'{domain}-calibration-metadata.json',meta)
        counts,placement,active,trace_meta=actual_counts(folder/domain,mid)
        if len(counts)<=FIT:continue
        totals=[counts[:FIT].sum(axis=0),counts[FIT:].sum(axis=0)]
        for budget in BUDGETS:
            plan=build_swap_plan(np.take_along_axis(totals[0].sum(axis=0)[active],placement[active],axis=1),
                                 placement[active],8,1,budget)
            proposed=placement.copy();proposed[active]=plan.placement
            payload=0;known=True
            for swap in plan.swaps:
                layer=int(active[swap.layer_id])+spec.dense_layers
                for expert in (swap.logical_a,swap.logical_b):
                    if (layer,expert) not in sizes:known=False
                    else:payload+=sizes[layer,expert]
            for part,actual in zip(('fit','holdout'),totals):
                peak,ratio,remote,total=metrics(actual,placement);new_peak,new_ratio,new_remote,_=metrics(actual,proposed)
                rows.append(dict(model=mid,domain=domain,scope='offline_planner_only',partition=part,
                                 forwards=FIT if part=='fit' else len(counts)-FIT,budget=budget,planned_pairs=len(plan.swaps),
                                 original_token_peak_sum=peak,simulated_token_peak_sum=new_peak,peak_reduction_pct=100*(1-new_peak/peak),
                                 original_worst_ratio=ratio,simulated_worst_ratio=new_ratio,total_assignments=total,
                                 original_remote_assignments=remote,simulated_remote_assignments=new_remote,remote_delta=new_remote-remote,
                                 planned_checkpoint_payload_bytes=payload if known else '',actual_migration=False))
    if rows:
        with (out/'replay.csv').open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (out/'provenance.md').write_text('Independent single-domain calibration from 512 unique actual native requests, with exact full-input hash intersection zero against current formal and dual test inputs. The source corpus is reused; complete source-document disjointness is unavailable in this branch. Each domain observed real native per-rank Prefill counts independently. AERO and EPLB were disabled. Raw counts and checkpoint payload metadata support offline token-proxy planning on first 16 forwards and chronological holdout. Remote assignment counts compare actual origin and simulated destination. Planned tensor payload is not measured IPC transfer cost. Raw inputs and recorder tensors remain private.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('capture','report'));parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--model',choices=('v3','glm53','v41flash'),required=True);parser.add_argument('--until');parser.add_argument('--port',type=int,default=31410);parser.add_argument('--out',type=Path)
    a=parser.parse_args();os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if a.action=='report':replay(a.root,a.model,a.out)
    else:
        private=(a.root/'private').resolve();end=run.deadline(a.until)
        with (private/'.campaign.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);capture(a.root,a.model,end,a.port)
