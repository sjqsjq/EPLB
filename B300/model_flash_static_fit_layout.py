"""Independent fit-selected no-replica native Flash static placement potential."""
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
import modern
from model_flash_long_window import capacity
from model_formal_arm_report import evidence,write_csv
from model_replay_costs import FIT,actual_counts,metrics
from replay_routes import build_swap_plan,compute_headroom
import run
from v3_dual_canonical import probes

SESSION='v41flash-static-fit-no-replica-01'


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v41flash-fixed-cohort-13',private/SESSION


def padded_work(counts,placement):
    global_raw=counts.sum(axis=1)
    aligned=(global_raw+127)//128*128
    return np.take_along_axis(aligned.sum(axis=0),placement,axis=1)


def peak(work):
    stats=compute_headroom(work,8,128)
    return int(stats.gpu_loads.max(axis=1).sum()),float(stats.ratios.max())


def prepare(root,out):
    private,prior,folder=paths(root)
    if not run.read(prior/'gate.json')['passed'] or not (prior/'prover-aero/done.json').is_file():
        raise ValueError('Prior native Flash13 evidence missing')
    counts,placement,active,_=actual_counts(private/'v41flash-independent-calibration-01/prover','v41flash')
    if placement.shape!=(40,384) or not np.array_equal(placement,np.tile(np.arange(384),(40,1))):
        raise ValueError('Independent actual calibration is not the trivial no-replica placement')
    if len(active)!=40 or len(counts)<=FIT:
        raise ValueError('Incomplete independent calibrated physical layer set')
    work=padded_work(counts[:FIT],placement)
    plan=build_swap_plan(work,placement,8,128,300)
    proposed=plan.placement
    if not plan.swaps or not np.all(np.sort(proposed,axis=1)==np.arange(384)):
        raise ValueError('Static fit plan is not a nonempty one-copy expert permutation')
    cross=proposed//48!=np.arange(384)//48
    folder.mkdir(exist_ok=False)
    mapping=folder/'frozen-fit-layout.json';run.write(mapping,dict(physical_to_logical_map=proposed.tolist()))
    layout_sha=hashlib.sha256(proposed.astype('<i4').tobytes()).hexdigest()
    rows=[]
    for label,partition in (('fit',counts[:FIT]),('holdout',counts[FIT:])):
        before,worst=peak(padded_work(partition,placement));after,after_worst=peak(padded_work(partition,proposed))
        raw_before,raw_worst,remote,_=metrics(partition.sum(axis=0),placement)
        raw_after,new_raw_worst,new_remote,_=metrics(partition.sum(axis=0),proposed)
        rows.append(dict(partition=label,actual_forward_count=len(partition),planned_pairs=len(plan.swaps),planner_steps=plan.steps,
             padded_peak_before=before,padded_peak_after=after,padded_peak_reduction_pct=100*(1-after/before),
             padded_worst_before=worst,padded_worst_after=after_worst,raw_peak_reduction_pct=100*(1-raw_after/raw_before),
             raw_worst_before=raw_worst,raw_worst_after=new_raw_worst,raw_remote_delta=new_remote-remote,actual_migration=False))
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'fit-holdout.csv',rows)
    proof=dict(model='v41flash',domain='prover',fit_forwards=FIT,holdout_forwards=len(counts)-FIT,
                planner_budget=300,actual_fit_planned_pairs=len(plan.swaps),physical_layer_count=40,logical_experts=384,
                extra_experts=0,proposed_cross_rank_slots=int(cross.sum()),proposed_active_cross_rank_layers=int(cross.any(axis=1).sum()),
                expected_mapping_sha256=layout_sha,mapping_file_sha256=run.sha(mapping))
    run.write(out/'proof.json',proof)
    (out/'provenance.md').write_text('Static layout frozen from real independent Prover fit16 forwards only: sum sender raw '
        'counts globally per forward, round by actual Flash alignment128, then sum the fit snapshots. The 300-step '
        'padded-work planner operates on all routed layers; each logical expert has exactly one physical slot. '
        'The chronological holdout17 is evaluated after freezing the layout. Neither fit nor holdout is the measured '
        'formal serving stream. Offline proxy metrics are not service timing or online migrations.\n')
    source=prior/'prover-identity';launch=run.read(source/'launch.json');flags=launch['flags']
    runtime=folder/'runtime';shutil.copytree(prior/'formal-runtime',runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    location=runtime/'sglang/srt/eplb/expert_location.py';code=location.read_text()
    anchor='''        return ExpertLocationMetadata.init_by_mapping(
            model_config,
            **data_dict,
            moe_ep_rank=moe_ep_rank,
        )'''
    if code.count(anchor)!=1:raise ValueError('Unexpected native direct-map initialization source')
    code=code.replace(anchor,'''        metadata = ExpertLocationMetadata.init_by_mapping(model_config, **data_dict, moe_ep_rank=moe_ep_rank)
        actual = metadata.physical_to_logical_map_cpu
        expected = torch.as_tensor(data_dict['physical_to_logical_map'], dtype=actual.dtype)
        dispatch = metadata.logical_to_rank_dispatch_physical_map.cpu()
        if not torch.equal(actual, expected) or not torch.equal(dispatch.long(), actual.argsort(dim=1)):
            raise RuntimeError("Frozen one-copy fit layout or dispatch inverse did not take effect")
        digest = __import__('hashlib').sha256(actual.to(torch.int32).contiguous().numpy().tobytes()).hexdigest()
        logger.info("[B300] static map verified rank=%d sha=%s", moe_ep_rank, digest)
        return metadata''')
    compile(code,str(location),'exec');location.write_text(code)
    manifest=run.read(prior/'manifest.json');manifest.update(fit_layout_proof=proof,source_native_identity_launch_sha256=run.sha(source/'launch.json'),
            static_layout_init_source_sha256=run.sha(location),native_combine=True,online_aero=False,native_eplb=False)
    run.write(folder/'manifest.json',manifest)


def execute(root,end):
    private,prior,folder=paths(root)
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    launch=run.read(prior/'prover-identity/launch.json');cmd,flags=launch['argv'],launch['flags']
    if '--enable-eplb' in cmd or '--ep-num-redundant-experts' in cmd or any(flags.get(k)!='0' for k in ('B300_MODERN_AERO','AERO_CANONICAL_MOE_SUM','AERO_NATIVE_RANK_REDUCE')):
        raise ValueError('Expected native no-replica source')
    if '--init-expert-location' in cmd:cmd[cmd.index('--init-expert-location')+1]=str(folder/'frozen-fit-layout.json')
    else:cmd.extend(('--init-expert-location',str(folder/'frozen-fit-layout.json')))
    flags['PYTHONPATH']=str(folder/'runtime')
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256']!=launch['workload_sha256']:raise ValueError('Frozen Prover stream differs')
    dest=folder/'static';dest.mkdir(exist_ok=False);run.write(dest/'launch.json',launch)
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial='static')
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),dest/'server.log')
            run.event(folder,'measuring',trial='static')
            with (dest/'client.log').open('w') as fp:
                subprocess.run([sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                                '--concurrency','128','--probes','4','--out',str(dest),'--reference',str(prior/'prover-identity')],
                                stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','static'))
    if not assess(root):raise RuntimeError('Static fit layout strict gate failed')
    run.write(dest/'done.json',dict(completed=True));run.event(folder,'done',trial='static')


def records(path):return [json.loads(line) for line in (path/'requests.jsonl').open()]


def assess(root):
    _,prior,folder=paths(root);path=folder/'static'
    if not (path/'summary.json').is_file():return False
    summary=run.read(path/'summary.json');audit=run.read(path/'audit.json');ranks,rank_ok=evidence(path,'static')
    expected=run.read(folder/'manifest.json')['fit_layout_proof']['expected_mapping_sha256']
    verified={}
    for line in (path/'server.log').open(errors='replace'):
        match=re.search(r'\[B300\] static map verified rank=(\d+) sha=([a-f0-9]{64})',line)
        if match:verified[int(match[1])]=match[2]
    initial=set(verified)==set(range(8)) and set(verified.values())=={expected}
    same=capacity(path,'static') is not None and capacity(path,'static')==capacity(prior/'prover-identity','identity')==capacity(prior/'prover-repeat','identity')
    obs=records(path);refs=[records(prior/f'prover-{arm}') for arm in ('identity','repeat')]
    exact=[round(4096*client.agreement(obs,ref)) for ref in refs] if len(obs)==4096 and not any('error' in r for r in obs) else []
    serial=probes(path) is not None and all(probes(path)==probes(prior/f'prover-{arm}') for arm in ('identity','repeat'))
    passed=bool(summary.get('valid') and exact==[4096,4096] and serial and initial and same and rank_ok and audit['active']
                and not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates')))
    run.write(path/'gate.json',dict(passed=passed,actual_initial_map_allrank_exact=initial,actual_same_native_pools=same,
              exact_to_native_identity=exact[0] if exact else None,exact_to_native_repeat=exact[1] if exact else None,serial_native_exact=serial,
              actual_online_samples=audit['sampled_forwards'],actual_online_searches=audit['searches'],actual_aero_commits=audit['commits'],actual_native_eplb_updates=audit['eplb_updates'],
              scope='validated_static_control' if passed else 'diagnostic'))
    write_csv(path/'initial-map-evidence.csv',[dict(rank=r,actual_map_sha256=digest,exact_to_frozen_fit=digest==expected) for r,digest in sorted(verified.items())])
    write_csv(path/'rank-evidence.csv',ranks)
    return passed


def report(root,out):
    _,prior,folder=paths(root);path=folder/'static';out.mkdir(parents=True,exist_ok=False)
    if (path/'summary.json').is_file():
        assess(root);summary=run.read(path/'summary.json');gate=run.read(path/'gate.json');obs=records(path)
        native=run.read(prior/'prover-identity/summary.json');rate=summary.get('requests_per_s')
        row=dict(scope=gate['scope'],completed=summary['completed'],errors=summary['errors'],
             exact_to_native_identity=gate['exact_to_native_identity'],exact_to_native_repeat=gate['exact_to_native_repeat'],
             observed_requests_per_s=rate,observed_mean_ttft_ms=summary.get('mean_ttft_ms'),
             observed_p90_ttft_ms=sorted(r['ttft_ms'] for r in obs if 'error' not in r)[math.ceil(.9*len(obs))-1] if len(obs)==4096 and not summary['errors'] else None,
             native_identity_requests_per_s=native['requests_per_s'],observed_pct_vs_identity=100*(rate/native['requests_per_s']-1) if rate else None,
             actual_online_updates=gate['actual_aero_commits']+gate['actual_native_eplb_updates'])
        write_csv(out/'summary.csv',[row])
        if len(obs)==4096 and not summary['errors']:
            ref=records(prior/'prover-identity')
            write_csv(out/'mismatch-positions.csv',[dict(index=i,start_s=a['start_s'],completion_s=a['end_s']) for i,(a,b) in enumerate(zip(obs,ref)) if a['output_sha256']!=b['output_sha256']])
    for name in ('gate.json','initial-map-evidence.csv','rank-evidence.csv'):
        if (path/name).is_file():shutil.copyfile(path/name,out/name)
    shutil.copyfile(folder/'manifest.json',out/'manifest.json')
    (out/'provenance.md').write_text('Native Flash Prover no-redundancy static potential, frozen before formal service from '
         'independent fit-only padded routes. The actual loaded one-copy map and dispatch inverse are verified on all ranks, '
         'online AERO collection and planning and all native dynamic EPLB are disabled. A successful result is a static '
         'control, not an online migration experiment. Strict native outputs and actual capacity equality are required.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--until');a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare(a.root,a.out)
    elif a.action=='report':report(a.root,a.out)
    else:
        def interrupted(*_):raise TimeoutError('Static fit control interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,run.deadline(a.until))
