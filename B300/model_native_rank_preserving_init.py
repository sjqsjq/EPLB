"""Actual GLM native +16 owner-preserving initialization correctness diagnostic."""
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
import run
from model_formal_arm_report import evidence,write_csv


def launch(root,end,primary_only=False):
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    private=(root/'private').resolve();original=private/'glm53-fixed-cohort-04'
    source=original/'book-static';folder=private/('glm53-native-primary-only-init-01' if primary_only else 'glm53-native-rank-preserving-init-01')
    folder.mkdir(exist_ok=False);runtime=folder/'runtime'
    plan=run.read(source/'launch.json');cmd,flags=plan['argv'],plan['flags']
    if any(flags.get(k)!='0' for k in ('B300_MODERN_AERO','AERO_CANONICAL_MOE_SUM','AERO_VIRTUAL_RANK_SUM','AERO_NATIVE_RANK_REDUCE')):
        raise ValueError('Initial layout diagnostic requires the native combine')
    if '--enable-eplb' in cmd or cmd[cmd.index('--ep-num-redundant-experts')+1]!='16':
        raise ValueError('Expected no-reorder native +16 source')
    shutil.copytree(flags['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    logical=256;local=32;extra=2;layers=78
    row=[expert for rank in range(8) for expert in (*range(rank*local,(rank+1)*local),rank*local,rank*local+1)]
    if len(row)!=272 or any(expert//local!=slot//(local+extra) for slot,expert in enumerate(row)):
        raise ValueError('Proposed physical layout changes primary rank ownership')
    map_file=folder/'initial-map.json'
    run.write(map_file,dict(physical_to_logical_map=[row for _ in range(layers)]))
    path=runtime/'sglang/srt/eplb/expert_location.py'
    code=path.read_text()
    anchor='''        return ExpertLocationMetadata.init_by_mapping(
            model_config,
            **data_dict,
            moe_ep_rank=moe_ep_rank,
        )'''
    if code.count(anchor)!=1:raise ValueError('Unexpected direct-map initialization path')
    code=code.replace(anchor,'''        metadata = ExpertLocationMetadata.init_by_mapping(
            model_config, **data_dict, moe_ep_rank=moe_ep_rank,
        )
        actual = metadata.physical_to_logical_map_cpu
        expected = torch.as_tensor(data_dict['physical_to_logical_map'], dtype=actual.dtype)
        owner = torch.arange(actual.shape[1], dtype=actual.dtype) // 34
        owner_ok = torch.equal(actual // 32, owner.expand_as(actual))
        exact = torch.equal(actual, expected)
        logger.info("[AERO-OWNER-INIT] rank=%d exact=%s owner=%s shape=%dx%d sha=%s", moe_ep_rank, exact,
                    owner_ok, *actual.shape, __import__('hashlib').sha256(actual.contiguous().numpy()).hexdigest())
        if not (exact and owner_ok):
            raise RuntimeError("Rank-preserving initialization did not take effect")
        return metadata''')
    if primary_only:
        anchor='        return metadata\n    elif "logical_count" in data_dict:'
        if code.count(anchor)!=1:
            raise ValueError('Unexpected direct-map publication boundary')
        code=code.replace(anchor,'''        dispatch = metadata.logical_to_rank_dispatch_physical_map
        logical = torch.arange(256, device=dispatch.device, dtype=dispatch.dtype)
        primary = (logical // 32 * 34 + logical % 32).expand_as(dispatch)
        selected_replicas = int((dispatch != primary).sum().item())
        dispatch.copy_(primary)
        logger.info("[AERO-OWNER-PRIMARY] rank=%d previous_replica_choices=%d actual_primary_only=%s sha=%s",
                    moe_ep_rank, selected_replicas, torch.equal(dispatch, primary),
                    __import__('hashlib').sha256(dispatch.cpu().contiguous().numpy()).hexdigest())
        return metadata
    elif "logical_count" in data_dict:''')
    compile(code,str(path),'exec');path.write_text(code)
    cmd[cmd.index('--init-expert-location')+1]=str(map_file)
    flags['PYTHONPATH']=str(runtime)
    run.write(folder/'launch.json',plan)
    run.write(folder/'manifest.json',dict(model='glm53',domain='book',actual_requests_target=384,
        source_launch_sha256=run.sha(source/'launch.json'),runtime_expert_location_sha256=run.sha(path),
        expected_layout_sha256=run.sha(map_file),ep=8,logical_experts=logical,physical_experts=len(row),
        layers=layers,redundant_per_rank=extra,primary_rank_owner_changes=0,enable_eplb=False,
        canonical=0,original_rank=0,primary_only_dispatch=primary_only))
    stream=private/'glm53-fixed-formal-input-01/book-4096-1024-1.jsonl'
    jobs,config=client.prepare(stream)
    if config['workload_sha256']!=plan['workload_sha256']:raise ValueError('Frozen native workload differs')
    run.event(folder,'starting',trial='owner-initialization')
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}"
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/glm53').resolve(),min(end-2700,time.time()+480),folder/'server.log')
            run.event(folder,'measuring',trial='owner-initialization')
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:384],128,1,120))
            run.write(folder/'requests.json',rows);run.write(folder/'timing.json',timing)
        finally:
            run.stop(proc)
    run.event(folder,'done',trial='owner-initialization')


def report(root,out,primary_only=False):
    private=(root/'private').resolve();folder=private/('glm53-native-primary-only-init-01' if primary_only else 'glm53-native-rank-preserving-init-01')
    original=private/'glm53-fixed-cohort-04'
    actual=run.read(folder/'requests.json') if (folder/'requests.json').is_file() else []
    refs={arm:[json.loads(line) for line in (original/f'book-{arm}/requests.jsonl').open()][:384] for arm in ('identity','repeat','static','eplb')}
    rank_maps={};dispatch_maps={}
    for line in (folder/'server.log').open(errors='replace'):
        if match:=re.search(r'\[AERO-OWNER-INIT\] rank=(\d+) exact=(True|False) owner=(True|False) shape=(\d+)x(\d+) sha=([a-f0-9]{64})',line):
            rank_maps[int(match[1])]=dict(rank=int(match[1]),map_exact=match[2]=='True',owner_exact=match[3]=='True',
                                        layers=int(match[4]),physical_experts=int(match[5]),map_sha256=match[6])
        if match:=re.search(r'\[AERO-OWNER-PRIMARY\] rank=(\d+) previous_replica_choices=(\d+) actual_primary_only=True sha=([a-f0-9]{64})',line):
            dispatch_maps[int(match[1])]=dict(rank=int(match[1]),actual_previous_replica_choices=int(match[2]),actual_primary_dispatch=True,dispatch_sha256=match[3])
    maps_ok=set(rank_maps)==set(range(8)) and all(r['map_exact'] and r['owner_exact'] for r in rank_maps.values()) and len({r['map_sha256'] for r in rank_maps.values()})==1
    complete=len(actual)==384 and not any('error' in r for r in actual)
    exact={arm:round(384*client.agreement(actual,ref)) for arm,ref in refs.items()} if complete else {}
    diffs=[]
    if complete:
        for index,row in enumerate(actual):
            if row['output_sha256']!=refs['identity'][index]['output_sha256']:
                diffs.append(dict(index=index,exact_to_repeat=row['output_sha256']==refs['repeat'][index]['output_sha256'],
                                  exact_to_prior_static=row['output_sha256']==refs['static'][index]['output_sha256']))
    ranks,_=evidence(folder,'identity')
    audit=engine.audit(folder/'server.log','identity')
    # Engine identity status rejects redundant experts by design; transaction evidence is evaluated separately.
    dispatch_ok=not primary_only or set(dispatch_maps)==set(range(8)) and len({r['dispatch_sha256'] for r in dispatch_maps.values()})==1
    passed=bool(maps_ok and dispatch_ok and complete and exact.get('identity')==384 and not audit['eplb_updates'] and not audit['commits'])
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'rank-initial-maps.csv',list(rank_maps.values()));write_csv(out/'rank-evidence.csv',ranks)
    write_csv(out/'mismatch-positions.csv',diffs)
    write_csv(out/'primary-dispatch-evidence.csv',list(dispatch_maps.values()))
    run.write(out/'gate.json',dict(passed=passed,actual_initial_owner_maps_verified=maps_ok,actual_completed=len(actual),
              exact_to_references=exact,actual_native_rebalances=audit['eplb_updates'],actual_aero_commits=audit['commits'],actual_primary_dispatch_verified=dispatch_ok if primary_only else None,
              prior_native_prefix_exact={arm:round(384*client.agreement(refs['identity'],ref)) for arm,ref in refs.items()}))
    shutil.copyfile(folder/'manifest.json',out/'manifest.json')
    (out/'provenance.md').write_text('Actual short native GLM Book diagnostic, +16 slots placed as two same-owner duplicate experts per rank, '
        'all original logical expert owners preserved. Actual live initial map is checked on every rank. No native dynamic rebalance '
        'or AERO is enabled. Output equality is checked against the same 384 frozen inputs from prior native Identity and other observed arms. '
        'This only isolates initialization correctness and does not establish redundant-expert load balancing or throughput.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('run','report'));p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--until')
    p.add_argument('--primary-only',action='store_true')
    a=p.parse_args();os.umask(0o077)
    if a.action=='report':report(a.root,a.out,a.primary_only)
    else:
        def interrupted(*_):raise TimeoutError('Native owner initialization interrupted')
        signal.signal(signal.SIGTERM,interrupted);launch(a.root,run.deadline(a.until),a.primary_only)
