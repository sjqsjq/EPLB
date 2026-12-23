"""Same-length and same-capacity native GLM control for the initial-layout diagnostics."""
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
from model_formal_arm_report import evidence,write_csv
import run

CAP=2521920


def launch(root,end):
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    private=(root/'private').resolve();source=private/'glm53-fixed-cohort-04/book-identity'
    folder=private/'glm53-native-matched-short-01';folder.mkdir(exist_ok=False);runtime=folder/'runtime'
    plan=run.read(source/'launch.json');cmd,flags=plan['argv'],plan['flags']
    shutil.copytree(private/'glm53-native-rank-preserving-init-01/runtime',runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    path=runtime/'sglang/srt/eplb/expert_location.py';code=path.read_text()
    anchor='''    if data == "trivial":
        return ExpertLocationMetadata.init_trivial(model_config, moe_ep_rank)'''
    if code.count(anchor)!=1:raise ValueError('Unexpected trivial initial map source')
    code=code.replace(anchor,'''    if data == "trivial":
        metadata = ExpertLocationMetadata.init_trivial(model_config, moe_ep_rank)
        actual = metadata.physical_to_logical_map_cpu
        identity = torch.equal(actual, torch.arange(actual.shape[1], dtype=actual.dtype).expand_as(actual))
        logger.info("[AERO-OWNER-SHORT] rank=%d identity=%s shape=%dx%d sha=%s", moe_ep_rank, identity,
                    *actual.shape, __import__('hashlib').sha256(actual.contiguous().numpy()).hexdigest())
        if not identity:
            raise RuntimeError("Matched native short initial map is not trivial")
        return metadata''')
    compile(code,str(path),'exec');path.write_text(code)
    if any(flags.get(k)!='0' for k in ('B300_MODERN_AERO','AERO_CANONICAL_MOE_SUM','AERO_VIRTUAL_RANK_SUM','AERO_NATIVE_RANK_REDUCE')):
        raise ValueError('Expected native canonical=0/original_rank=0')
    if '--max-total-tokens' in cmd:cmd[cmd.index('--max-total-tokens')+1]=str(CAP)
    else:cmd.extend(('--max-total-tokens',str(CAP)))
    flags['PYTHONPATH']=str(runtime);run.write(folder/'launch.json',plan)
    run.write(folder/'manifest.json',dict(model='glm53',domain='book',requests=384,concurrency=128,requested_capacity=CAP,
             redundant_experts=0,canonical=0,original_rank=0,source_launch_sha256=run.sha(source/'launch.json'),
             actual_map_logger_sha256=run.sha(path)))
    jobs,config=client.prepare(private/'glm53-fixed-formal-input-01/book-4096-1024-1.jsonl')
    if config['workload_sha256']!=plan['workload_sha256']:raise ValueError('Frozen workload differs')
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial='matched-short-native')
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/glm53').resolve(),min(end-2700,time.time()+480),folder/'server.log')
            run.event(folder,'measuring',trial='matched-short-native')
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:384],128,1,120))
            run.write(folder/'requests.json',rows);run.write(folder/'timing.json',timing)
        finally:run.stop(proc)
    run.event(folder,'done',trial='matched-short-native')


def report(root,out):
    private=(root/'private').resolve();folder=private/'glm53-native-matched-short-01';prior=private/'glm53-fixed-cohort-04'
    actual=run.read(folder/'requests.json') if (folder/'requests.json').is_file() else []
    long=[json.loads(line) for line in (prior/'book-identity/requests.jsonl').open()][:384]
    oldrepeat=[json.loads(line) for line in (prior/'book-repeat/requests.jsonl').open()][:384]
    owner=run.read(private/'glm53-native-rank-preserving-init-01/requests.json');primary=run.read(private/'glm53-native-primary-only-init-01/requests.json')
    maps={}
    for line in (folder/'server.log').open(errors='replace'):
        if match:=re.search(r'\[AERO-OWNER-SHORT\] rank=(\d+) identity=(True|False) shape=(\d+)x(\d+) sha=([a-f0-9]{64})',line):
            maps[int(match[1])]=dict(rank=int(match[1]),actual_identity=match[2]=='True',layers=int(match[3]),experts=int(match[4]),map_sha256=match[5])
    actual_ranks,_=evidence(folder,'identity')
    same_pool=len(actual_ranks)==8 and all(r['kv_tokens']==CAP for r in actual_ranks)
    maps_ok=set(maps)==set(range(8)) and all(r['actual_identity'] for r in maps.values()) and len({r['map_sha256'] for r in maps.values()})==1
    complete=len(actual)==384 and not any('error' in r for r in actual)
    rows=[];positions=[]
    if complete:
        for name,ref in (('long_native_identity',long),('long_native_repeat',oldrepeat),('owner_preserving_short',owner),('primary_only_short',primary)):
            rows.append(dict(reference=name,exact_to_matched_short=round(384*client.agreement(actual,ref))))
        for i,(a,b,c,d,e) in enumerate(zip(actual,long,oldrepeat,owner,primary)):
            if len({r['output_sha256'] for r in (a,b,c,d,e)})!=1:
                positions.append(dict(index=i,matched_short_exact_long=a['output_sha256']==b['output_sha256'],
                     matched_short_exact_repeat=a['output_sha256']==c['output_sha256'],
                     matched_short_exact_owner=a['output_sha256']==d['output_sha256'],
                     matched_short_exact_primary=a['output_sha256']==e['output_sha256']))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'agreement.csv',rows);write_csv(out/'positions.csv',positions)
    write_csv(out/'initial-map-evidence.csv',list(maps.values()));write_csv(out/'rank-evidence.csv',actual_ranks)
    audit=engine.audit(folder/'server.log','identity')
    run.write(out/'gate.json',dict(actual_completed=len(actual),actual_capacity_matched=same_pool,actual_initial_identity_allrank=maps_ok,
             actual_native_rebalances=audit['eplb_updates'],actual_aero_commits=audit['commits']))
    shutil.copyfile(folder/'manifest.json',out/'manifest.json')
    (out/'provenance.md').write_text('Actual zero-redundancy native GLM384 short control with identical C128 input prefix and '
       'explicit capacity target of the owner-preserving and primary-only initial-layout diagnostics. Actual all-rank '
       'capacity and identity starting mapping are checked. The old full4096 prefix has different tail batching. Output '
       'agreement against actual short variants and old longer controls is preserved; no service throughput conclusion is made.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('run','report'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--until');a=p.parse_args();os.umask(0o077)
    if a.action=='report':report(a.root,a.out)
    else:
        def interrupted(*_):raise TimeoutError('GLM matched short native interrupted')
        signal.signal(signal.SIGTERM,interrupted);launch(a.root,run.deadline(a.until))
