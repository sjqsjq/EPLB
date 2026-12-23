"""Same-capacity V3 native one-copy frozen-fit service diagnostic."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

import client
import engine
from model_formal_arm_report import evidence,write_csv
from model_replay_costs import FIT,actual_counts
from replay_routes import build_swap_plan
import run
from v3_dual_canonical import probes

CAP=1767296


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v3-fixed-cohort-06',private/'v3-static-fit-no-replica-01'


def prepare(root,proof_path):
    private,prior,folder=paths(root);proof=run.read(proof_path)
    counts,identity,active,_=actual_counts(private/'v3-independent-calibration-01/prover','v3')
    if len(active)!=58 or identity.shape!=(58,256) or len(counts)!=33:raise ValueError('Actual V3 route calibration missing')
    fit=((counts[:FIT].sum(axis=1)+127)//128*128).sum(axis=0)
    plan=build_swap_plan(fit,identity,8,128,300)
    full=np.concatenate((np.tile(np.arange(256),(3,1)),plan.placement),axis=0)
    digest=hashlib.sha256(full.astype('<i4').tobytes()).hexdigest()
    if digest!=proof['proposed_physical_map_sha256'] or not np.array_equal(np.sort(full,axis=1),np.tile(np.arange(256),(61,1))):
        raise ValueError('Independent frozen plan differs')
    for ref in ('identity','repeat'):
        ranks,valid=evidence(prior/f'prover-{ref}','identity')
        if not valid or len(ranks)!=8 or any(r['kv_tokens']!=CAP for r in ranks):raise ValueError('Actual native shared-capacity reference missing')
    folder.mkdir(exist_ok=False);mapping=folder/'frozen-fit-layout.json';run.write(mapping,dict(physical_to_logical_map=full.tolist()))
    source=prior/'prover-repeat';launch=run.read(source/'launch.json');runtime=folder/'runtime'
    shutil.copytree(launch['flags']['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    location=runtime/'sglang/srt/eplb/expert_location.py';code=location.read_text()
    anchor='''        return ExpertLocationMetadata.init_by_mapping(
            server_args,
            model_config,
            **data_dict,
            moe_ep_rank=moe_ep_rank,
        )'''
    if code.count(anchor)!=1:raise ValueError('Unexpected legacy mapping loader anchor')
    code=code.replace(anchor,'''        metadata = ExpertLocationMetadata.init_by_mapping(server_args, model_config, **data_dict, moe_ep_rank=moe_ep_rank)
        actual = metadata.physical_to_logical_map_cpu
        expected = torch.as_tensor(data_dict['physical_to_logical_map'], dtype=actual.dtype)
        dispatch = metadata.logical_to_rank_dispatch_physical_map.cpu()
        if not torch.equal(actual, expected) or not torch.equal(dispatch.long(), actual.argsort(dim=1)):
            raise RuntimeError("Frozen one-copy V3 map or dispatch inverse did not take effect")
        digest = __import__('hashlib').sha256(actual.to(torch.int32).contiguous().numpy().tobytes()).hexdigest()
        logger.info("[B300] static map verified rank=%d sha=%s", moe_ep_rank, digest)
        return metadata''')
    compile(code,str(location),'exec');location.write_text(code)
    run.write(folder/'manifest.json',dict(independent_fit_proof=proof,source_repeat_launch_sha256=run.sha(source/'launch.json'),
        frozen_map_file_sha256=run.sha(mapping),actual_map_expected_sha256=digest,patched_static_map_source_sha256=run.sha(location),
        requested_kv_tokens=CAP,canonical=0,original_rank=0,online_aero=False,online_eplb=False))


def execute(root,end):
    private,prior,folder=paths(root)
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    source=prior/'prover-repeat';launch=run.read(source/'launch.json');cmd,flags=launch['argv'],launch['flags']
    if any(flags.get(k)!='0' for k in ('AERO_CANONICAL_MOE_SUM','AERO_NATIVE_RANK_REDUCE')) or '--enable-eplb' in cmd or '--enable-pb-oeplb' in cmd:
        raise ValueError('Expected native same-stack no-update source')
    flags['PYTHONPATH']=str(folder/'runtime')
    for key,value in (('--init-expert-location',str(folder/'frozen-fit-layout.json')),('--max-total-tokens',str(CAP))):
        if key in cmd:cmd[cmd.index(key)+1]=value
        else:cmd.extend((key,value))
    stream=private/'v3-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256']!=launch['workload_sha256']:raise ValueError('Original native stream differs')
    dest=folder/'static';dest.mkdir(exist_ok=False);run.write(dest/'launch.json',launch)
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial='static')
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,(root/'models/v3').resolve(),dest/'server.log',min(end-2700,time.time()+480));run.event(folder,'measuring',trial='static')
            with (dest/'client.log').open('wb') as fp:
                subprocess.run([sys.executable,str(run.HERE/'client.py'),'--url',url,'--requests',str(stream),'--concurrency','128','--probes','4','--out',str(dest),'--reference',str(source)],stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','static'))
    if not assess(root):raise RuntimeError('Native V3 static strict gate failed')
    run.write(dest/'done.json',dict(completed=True));run.event(folder,'done',trial='static')


def records(path):return [json.loads(s) for s in (path/'requests.jsonl').open()]


def assess(root):
    _,prior,folder=paths(root);dest=folder/'static'
    if not (dest/'summary.json').is_file():return False
    summary=run.read(dest/'summary.json');audit=run.read(dest/'audit.json');rank_rows,rank_ok=evidence(dest,'static')
    matches={}
    for line in (dest/'server.log').open(errors='replace'):
        if m:=re.search(r'\[B300\] static map verified rank=(\d+) sha=([a-f0-9]{64})',line):matches[int(m[1])]=m[2]
    actual_map=set(matches)==set(range(8)) and set(matches.values())=={run.read(folder/'manifest.json')['actual_map_expected_sha256']}
    actual=records(dest);complete=len(actual)==4096 and not any('error' in r for r in actual)
    refs=[prior/'prover-identity',prior/'prover-repeat'];exact=[round(4096*client.agreement(actual,records(p))) for p in refs] if complete else []
    serial=probes(dest) is not None and all(probes(dest)==probes(p) for p in refs)
    capacity=len(rank_rows)==8 and all(r['kv_tokens']==CAP for r in rank_rows)
    no_updates=not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates'))
    passed=bool(summary.get('valid') and exact==[4096,4096] and serial and actual_map and capacity and no_updates and audit['active'] and rank_ok)
    run.write(dest/'gate.json',dict(passed=passed,actual_completed=summary.get('completed'),exact_to_native_identity=exact[0] if exact else None,
        exact_to_native_repeat=exact[1] if exact else None,serial_exact=serial,actual_initial_map_verified=actual_map,actual_same_capacity=capacity,
        actual_online_updates=audit['commits']+audit['eplb_updates'],observed_req_s=summary.get('requests_per_s'),
        observed_mean_ttft_ms=summary.get('mean_ttft_ms'),observed_p90_ttft_ms=sorted(r['ttft_ms'] for r in actual)[math.ceil(.9*4096)-1] if complete else None,
        actual_native_identity_req_s=run.read(refs[0]/'summary.json')['requests_per_s'],actual_native_repeat_req_s=run.read(refs[1]/'summary.json')['requests_per_s']))
    write_csv(dest/'rank-evidence.csv',rank_rows);write_csv(dest/'initial-map.csv',[dict(rank=r,actual_map_sha256=d) for r,d in sorted(matches.items())]);return passed


def report(root,out):
    _,prior,folder=paths(root);dest=folder/'static';out.mkdir(parents=True,exist_ok=False)
    assess(root)
    if (dest/'gate.json').exists():
        write_csv(out/'summary.csv',[run.read(dest/'gate.json')])
        for name in ('rank-evidence.csv','initial-map.csv'):
            if (dest/name).exists():shutil.copyfile(dest/name,out/name)
        actual=records(dest);identity=records(prior/'prover-identity');repeat=records(prior/'prover-repeat')
        if len(actual)==len(identity)==len(repeat)==4096 and not any('error' in r for r in actual):
            write_csv(out/'mismatch-positions.csv',[dict(index=a['index'],completion_s=a['end_s'],
                native_references_agree=b['output_sha256']==c['output_sha256'],match_identity=a['output_sha256']==b['output_sha256'],
                match_repeat=a['output_sha256']==c['output_sha256']) for a,b,c in zip(actual,identity,repeat)
                if a['output_sha256']!=b['output_sha256'] or a['output_sha256']!=c['output_sha256']])
    run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Same-stack legacy native V3 Prover no-replica frozen static fit. Independent real fit16 '
        'selected 300-step plan and holdout17 verified proxy reduction before service. The actual physical map includes three unchanged dense rows. '
        'The actual legacy native repeat runtime and original combine are reused, and the capacity cap equals both existing native controls. '
        'All eight ranks verify loaded map/inverse and actual pool. Exact outputs and serial probes plus zero online updates are required. '
        'Static potential only; any failure is a diagnostic and no online AERO performance is claimed.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run','report'));p.add_argument('--root',type=Path,required=True);p.add_argument('--proof',type=Path);p.add_argument('--out',type=Path);p.add_argument('--until');a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare(a.root,a.proof)
    elif a.action=='report':report(a.root,a.out)
    else:
        def interrupted(*_):raise TimeoutError('V3 static control interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,run.deadline(a.until))
