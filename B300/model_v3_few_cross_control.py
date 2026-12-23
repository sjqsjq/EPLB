"""Four independently selected cross-rank expert pairs on a validated rank-local static map."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import Request

import numpy as np
import client
from convert_native_routes import convert
import engine
from model_formal_arm_report import evidence,write_csv
from model_fixed_cohort import install_atomic_cohorts
from model_replay_costs import FIT,actual_counts
from patch_route_recorder import patch as patch_recorder
from replay_routes import build_swap_plan
import run
from v3_dual_canonical import probes

CAP=1767296


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v3-fixed-cohort-06',private/'v3-static-few-cross-01'


def prepare(root):
    private,prior,folder=paths(root);local=private/'v3-static-rank-local-01'
    if not run.read(local/'static/gate.json')['passed']:raise ValueError('Actual owner-preserving static control gate missing')
    counts,identity,active,meta=actual_counts(private/'v3-independent-calibration-01/prover','v3')
    plan=build_swap_plan(((counts[:FIT].sum(axis=1)+127)//128*128).sum(axis=0),identity,8,128,300)
    original=np.asarray(run.read(local/'frozen-fit-layout.json')['physical_to_logical_map']);mapping=original.copy();chosen=[];layers=set()
    for swap in plan.swaps:
        layer=int(swap.layer_id)+3
        if layer in layers or swap.logical_a//32==swap.logical_b//32:continue
        a=int(np.flatnonzero(mapping[layer]==swap.logical_a)[0]);b=int(np.flatnonzero(mapping[layer]==swap.logical_b)[0]);mapping[layer,a],mapping[layer,b]=mapping[layer,b],mapping[layer,a]
        chosen.append(dict(physical_layer=layer,logical_a=int(swap.logical_a),logical_b=int(swap.logical_b),physical_a=a,physical_b=b));layers.add(layer)
        if len(chosen)==4:break
    if len(chosen)!=4 or int((mapping!=original).sum())!=8 or int((mapping//32!=np.arange(256)//32).sum())!=8:
        raise ValueError('Expected exactly four independent cross-rank pairs')
    folder.mkdir(exist_ok=False);run.write(folder/'frozen-fit-layout.json',dict(physical_to_logical_map=mapping.tolist()))
    digest=hashlib.sha256(mapping.astype('<i4').tobytes()).hexdigest();runtime=folder/'runtime'
    shutil.copytree(local/'runtime',runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    loader=runtime/'sglang/srt/layers/moe/fused_moe_triton/layer.py';text=loader.read_text()
    anchor='                           and expert_id // 32 == self.moe_ep_rank\n'
    if text.count(anchor)!=1:raise ValueError('Unexpected actual load audit anchor')
    text=text.replace(anchor,'');compile(text,str(loader),'exec');loader.write_text(text)
    dispatcher=runtime/'sglang/srt/layers/moe/token_dispatcher/deepep.py';text=dispatcher.read_text()
    anchor='logger.info("[AERO-NATIVE-RANK] layer=%d native original-rank reconstruction active verify=%d",self._virtual_layer_id,self._native_verify)'
    if text.count(anchor)!=1:raise ValueError('Unexpected legacy original-rank audit anchor')
    text=text.replace(anchor,'logger.info("[AERO-NATIVE-RANK] layer=%d native original-rank reconstruction active verify=%d direct=%d",self._virtual_layer_id,self._native_verify,self._native_direct)');compile(text,str(dispatcher),'exec');dispatcher.write_text(text)
    patch_recorder(runtime/'sglang')
    run.write(folder/'manifest.json',dict(source_local_gate_sha256=run.sha(local/'static/gate.json'),source_local_map_sha256=run.sha(local/'frozen-fit-layout.json'),
        selected_independent_fit_pairs=chosen,actual_expected_map_sha256=digest,owner_changed_slots=8,physical_layers=61,requested_kv_tokens=CAP,
        native_source_launch_sha256=run.sha(prior/'prover-repeat/launch.json'),runtime_loader_sha256=run.sha(loader),runtime_dispatcher_sha256=run.sha(dispatcher),
        actual_capture_model_revision=meta['model_revision'],capture_requests=80,actual_source='independent fit selection, no formal outputs used'))


def prepare_probes(root):
    _,_,folder=paths(root);runtime=folder/'runtime';targets=run.read(folder/'target-cohorts.json')
    if len(targets)!=10 or any(len(t['indices'])!=8 or t['target_index'] not in t['indices'] for t in targets):raise ValueError('Actual frozen targeted cohorts missing')
    install_atomic_cohorts(runtime,'v3')
    package=runtime/'sglang/srt';helper=package/'managers/pb_oeplb/cohort_trace.py';shutil.copyfile(run.HERE/'model_fixed_cohort_hooks.py',helper)
    runner=package/'model_executor/model_runner.py';text=runner.read_text();anchor='        self.forward_pass_id += 1\n'
    if text.count(anchor)!=1:raise ValueError('Unexpected actual native forward anchor')
    text=text.replace(anchor,anchor+'        from sglang.srt.managers.pb_oeplb import cohort_trace\n        cohort_trace.begin(self, forward_batch)\n');compile(text,str(runner),'exec');runner.write_text(text)
    manifest=run.read(folder/'manifest.json');manifest.update(capture_requests=80,actual_target_cohort_sha256=run.sha(folder/'target-cohorts.json'),
        actual_target_groups=10,actual_fixed_cohort_source_sha256=run.sha(helper),actual_atomic_dispatch_source_sha256=run.sha(package/'managers/data_parallel_controller.py'))
    run.write(folder/'manifest.json',manifest)


def prepare_sparse(root):
    _,_,folder=paths(root)
    baseline=folder/'original-rank/gate.json'
    if not run.read(baseline)['strict_output_gate']:
        raise ValueError('Strict same-map original-rank baseline required')
    from patch_sparse_native_handle import patch
    from model_sparse_probe_diagnostic import use_cached_dummy
    runtime=folder/'runtime-sparse'
    shutil.copytree(folder/'runtime',runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    package=runtime/'sglang'
    patch(run.HERE,package)
    use_cached_dummy(package)
    moe=package/'srt/layers/moe'
    run.write(folder/'sparse-manifest.json',dict(original_rank_gate_sha256=run.sha(baseline),
        same_frozen_layout_sha256=run.sha(folder/'frozen-fit-layout.json'),cached_dummy=True,
        sparse_handle='optimized',dispatcher_sha256=run.sha(moe/'token_dispatcher/deepep.py'),
        sparse_reduce_sha256=run.sha(moe/'sparse_native_reduce.py'),
        sparse_exchange_sha256=run.sha(moe/'sparse_exchange.py')))


def target_requests(url,http,jobs,targets,capture):
    results=[]
    for group in targets:
        indices=group['indices'];(capture/'cohort').write_text('batch-'+str(group['group']))
        body=dict(input_ids=[json.loads(jobs[i][1])['input_ids'] for i in indices],sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True),
            stream=False,data_parallel_rank=group['pinned_rank'],return_logprob=True,top_logprobs_num=2)
        with http.open(Request(url+'/generate',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=120) as response:outputs=json.load(response)
        if not isinstance(outputs,list) or len(outputs)!=8:raise ValueError('Actual pinned targeted cohort response differs')
        for index,output in zip(indices,outputs):
            ids=output['output_ids'];meta=output['meta_info']
            if not client.token_ids(ids) or len(ids)!=1 or meta['prompt_tokens']!=1024:raise ValueError('Actual targeted output missing')
            top=meta.get('output_top_logprobs');gap=None
            if top and len(top[0])>=2:gap=float(top[0][0][0])-float(top[0][1][0])
            results.append(dict(group=group['group'],index=index,target=index==group['target_index'],input_sha256=jobs[index][0]['input_sha256'],output_sha256=client.digest(ids),top2_gap=gap))
        run.write(capture/'requests.json',results)
    (capture/'cohort').unlink(missing_ok=True)
    return results


def membership(capture,targets):
    batches={}
    for rank in range(8):
        path=capture/f'rank-{rank}.jsonl'
        if not path.is_file():return False,[]
        for line in path.open():
            r=json.loads(line)
            if r['kind']=='batch':batches.setdefault((r['cohort'],r['forward']),{})[rank]=r
    groups=[];good=True
    for target in targets:
        cohort='batch-'+str(target['group']);steps=[];pinned=target['pinned_rank']
        for (label,f),ranks in sorted(batches.items()):
            if label!=cohort or not any(r['is_extend'] and r['tokens']>0 for r in ranks.values()):continue
            if set(ranks)!=set(range(8)) or any(r['tokens'] for rank,r in ranks.items() if rank!=pinned):good=False
            steps.append([dict(rank=rank,tokens=r['tokens'],lengths=r['lengths'],input_sha256=r['input_sha256'],mode=r['mode']) for rank,r in sorted(ranks.items())])
        if sum(r['tokens'] for step in steps for r in step)!=8192:good=False
        groups.append(dict(group=target['group'],pinned_rank=pinned,actual_steps=steps))
    run.write(capture/'actual-cohort-membership.json',groups)
    return good,groups


def execute(root,arm,end):
    private,prior,folder=paths(root)
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    if arm=='original-rank' and not run.read(folder/'native/gate.json')['actual_structural_gate']:raise ValueError('Actual native structural gate required')
    launch=run.read(prior/'prover-repeat/launch.json');cmd,flags=launch['argv'],launch['flags']
    flags['PYTHONPATH']=str(folder/('runtime-sparse' if arm=='sparse' else 'runtime'))
    if arm=='sparse':
        if not run.read(folder/'original-rank/gate.json')['strict_output_gate']:raise ValueError('Original-rank strict gate required')
        flags['AERO_SPARSE_NATIVE_HANDLE']='optimized'
    for key in ('AERO_CANONICAL_MOE_SUM','AERO_VIRTUAL_RANK_SUM','AERO_NATIVE_RANK_REDUCE'):flags[key]='0' if arm=='native' else '1'
    dest=folder/arm;dest.mkdir(exist_ok=False);capture=dest/'capture';capture.mkdir();recorder=capture/'recorder';recorder.mkdir()
    flags['SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR']=str(recorder);flags['B300_COHORT_TRACE']=str(capture)
    for key,value in (('--init-expert-location',str(folder/'frozen-fit-layout.json')),('--max-total-tokens',str(CAP)),('--expert-distribution-recorder-mode','per_pass')):
        if key in cmd:cmd[cmd.index(key)+1]=value
        else:cmd.extend((key,value))
    stream=private/'v3-fixed-formal-input-01/prover-4096-1024-1.jsonl';jobs,config=client.prepare(stream)
    if config['workload_sha256']!=launch['workload_sha256']:raise ValueError('Original frozen stream differs')
    run.write(dest/'launch.json',launch);url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";http=run.build_opener(run.ProxyHandler({}));run.event(folder,'starting',trial=arm)
    def control(name):
        request=Request(url+'/'+name+'_expert_distribution_record',data=b'',method='POST')
        with http.open(request,timeout=90) as reply:
            if reply.status!=200:raise RuntimeError('Actual native recorder control failed')
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,(root/'models/v3').resolve(),dest/'server.log',min(end-2700,time.time()+480));run.event(folder,'measuring',trial=arm)
            with (dest/'client.log').open('wb') as fp:
                subprocess.run([sys.executable,str(run.HERE/'client.py'),'--url',url,'--requests',str(stream),'--concurrency','128','--probes','4','--out',str(dest),'--reference',str(prior/'prover-repeat')],stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(600,end-2700-time.time()))
            control('start');run.event(folder,'capturing',trial=arm)
            target_requests(url,http,jobs,run.read(folder/'target-cohorts.json'),capture)
            control('stop');control('dump')
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','static'))
    if not assess(root,arm):raise RuntimeError('Actual static few-cross structural/count gate failed')
    run.event(folder,'done',trial=arm)


def records(path):return [json.loads(s) for s in (path/'requests.jsonl').open()]


def assess(root,arm):
    private,prior,folder=paths(root);dest=folder/arm;capture=dest/'capture';manifest=run.read(folder/'manifest.json')
    if not (dest/'summary.json').is_file():return False
    actual=records(dest);summary=run.read(dest/'summary.json');audit=run.read(dest/'audit.json');ranks,rank_ok=evidence(dest,'static')
    refs=[prior/'prover-identity',prior/'prover-repeat'];complete=len(actual)==4096 and not any('error' in r for r in actual)
    exact=[round(4096*client.agreement(actual,records(ref))) for ref in refs] if complete else []
    serial=probes(dest) is not None and all(probes(dest)==probes(ref) for ref in refs)
    same=len(ranks)==8 and all(r['kv_tokens']==CAP for r in ranks)
    mapping=np.asarray(run.read(folder/'frozen-fit-layout.json')['physical_to_logical_map']);expected={(l,int(mapping[l,p]),int(p),shard,kind) for l,p in zip(*np.where(mapping!=np.arange(256))) for shard in ('w1','w2','w3') for kind in ('weight','scale')}
    maps={};loads=[];direct={};sparse=set();cross_layers={p['physical_layer'] for p in manifest['selected_independent_fit_pairs']}
    for line in (dest/'server.log').open(errors='replace'):
        if m:=re.search(r'\[B300\] static map verified rank=(\d+) sha=([a-f0-9]{64})',line):maps[int(m[1])]=m[2]
        if m:=re.search(r'\[B300-LOCAL076-LOAD\] layer=(\d+) logical=(\d+) physical=(\d+) shard=(w[123]) kind=(weight|scale) bytes=(\d+)',line):
            rank=engine._RANK.search(line);l,logical,p=map(int,m.groups()[:3]);shard,kind=m[4],m[5];amount=int(m[6])
            if not rank or int(rank[1])!=p//32 or amount<=0:raise ValueError('Actual loader copy rank differs')
            loads.append(dict(rank=int(rank[1]),physical_layer=l,logical_expert=logical,physical_slot=p,shard=shard,kind=kind,verified_bytes=amount))
        if m:=re.search(r'\[AERO-NATIVE-RANK\] layer=(\d+) native original-rank reconstruction active verify=(\d+) direct=(\d+)',line):
            rank=engine._RANK.search(line)
            if rank:direct[(int(rank[1]),int(m[1]))]=bool(int(m[3]))
        if arm=='sparse' and (m:=re.search(r'\[AERO-SPARSE-NATIVE\] layer=(\d+) mode=optimized original handle active',line)):
            rank=engine._RANK.search(line)
            if rank:sparse.add((int(rank[1]),int(m[1])))
    map_ok=set(maps)==set(range(8)) and set(maps.values())=={manifest['actual_expected_map_sha256']}
    loaded={(r['physical_layer'],r['logical_expert'],r['physical_slot'],r['shard'],r['kind']) for r in loads};load_ok=loaded==expected and len(loads)==len(expected)
    rank_path_ok=not direct if arm=='native' else set(direct)=={(r,l) for r in range(8) for l in range(3,61)} and all(v==(l not in cross_layers) for (r,l),v in direct.items())
    if arm=='sparse':
        rank_path_ok=(sparse=={(r,l) for r in range(8) for l in cross_layers} and
            set(direct)=={(r,l) for r in range(8) for l in range(3,61) if l not in cross_layers} and all(direct.values()))
        write_csv(dest/'sparse-rank-path.csv',[dict(rank=r,physical_layer=l,actual_optimized_handle=True) for r,l in sorted(sparse)])
    write_csv(dest/'load-byte-evidence.csv',loads);write_csv(dest/'initial-map.csv',[dict(rank=r,map_sha256=d) for r,d in sorted(maps.items())]);write_csv(dest/'original-rank-path.csv',[dict(rank=r,physical_layer=l,actual_direct=v) for (r,l),v in sorted(direct.items())])
    count_ok=False;actual_capture_forwards=None;capture_exact=None
    if (capture/'requests.json').is_file() and len(list((capture/'recorder').glob('*.pt')))==8:
        if not (capture/'routes.jsonl').exists():
            convert(sorted((capture/'recorder').glob('*.pt')),capture/'routes.jsonl','v3',f'v3-local076-few-cross-{arm}',manifest['actual_capture_model_revision'],'0.5.6.post2',[])
        captured,placement,active,meta=actual_counts(capture,'v3');requests=run.read(capture/'requests.json')
        tokens=int(captured.sum(axis=(1,2,3)).sum()//(58*8))
        count_ok=bool(np.array_equal(placement,mapping[3:]) and tokens==80*1024 and len(requests)==80 and not any('error' in r for r in requests))
        actual_capture_forwards=len(captured)
        if count_ok:
            reference=records(refs[0]);capture_exact=sum(r['output_sha256']==reference[r['index']]['output_sha256'] for r in requests);rows=[]
            membership_ok,groups=membership(capture,run.read(folder/'target-cohorts.json'));count_ok=count_ok and membership_ok
            write_csv(dest/'target-probe.csv',[dict(group=r['group'],index=r['index'],target=r['target'],actual_native_output_exact=r['output_sha256']==reference[r['index']]['output_sha256'],actual_top2_gap=r['top2_gap']) for r in requests])
            write_csv(dest/'target-cohort-membership.csv',[dict(group=g['group'],pinned_rank=g['pinned_rank'],actual_prefill_steps=len(g['actual_steps']),actual_tokens=sum(r['tokens'] for step in g['actual_steps'] for r in step),actual_membership_verified=membership_ok) for g in groups])
            for f,counts in enumerate(captured):
                raw=counts.sum(axis=0)
                for pair in manifest['selected_independent_fit_pairs']:
                    l=pair['physical_layer']-3;p=np.take_along_axis(raw[l],placement[l],axis=0);aligned=(p+127)//128*128
                    for r in range(8):
                        rows.append(dict(forward_ordinal=f,physical_layer=l+3,rank=r,actual_raw_assignments=int(p[r*32:(r+1)*32].sum()),actual_aligned_rows=int(aligned[r*32:(r+1)*32].sum()),
                            actual_selected_logical_a=int(raw[l,pair['logical_a']]),actual_selected_logical_b=int(raw[l,pair['logical_b']])))
            write_csv(dest/'actual-cross-layer-counts.csv',rows)
    zero=not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates'))
    structural=bool(complete and rank_ok and same and map_ok and load_ok and rank_path_ok and count_ok and zero and audit['active'])
    run.write(dest/'gate.json',dict(actual_structural_gate=structural,strict_output_gate=structural and exact==[4096,4096] and serial,
      actual_completed=summary.get('completed'),exact_to_identity=exact[0] if exact else None,exact_to_repeat=exact[1] if exact else None,actual_serial_exact=serial,
      actual_same_capacity=same,actual_map_verified=map_ok,actual_all_load_bytes_verified=load_ok,actual_expected_load_shards=len(expected),actual_loaded_shards=len(loads),
      actual_weight_verified_bytes=sum(r['verified_bytes'] for r in loads if r['kind']=='weight'),actual_scale_verified_bytes=sum(r['verified_bytes'] for r in loads if r['kind']=='scale'),
      actual_original_rank_path_verified=rank_path_ok,actual_count_capture_verified=count_ok,actual_capture_forwards=actual_capture_forwards,actual_capture_exact=capture_exact,actual_online_updates=0 if zero else None,
      observed_requests_per_s=summary.get('requests_per_s'),observed_mean_ttft_ms=summary.get('mean_ttft_ms')))
    write_csv(dest/'rank-evidence.csv',ranks);return structural


def report(root,arm,out):
    _,_,folder=paths(root);dest=folder/arm;out.mkdir(parents=True,exist_ok=False);assess(root,arm)
    if (dest/'gate.json').exists():write_csv(out/'summary.csv',[run.read(dest/'gate.json')])
    for name in ('load-byte-evidence.csv','initial-map.csv','original-rank-path.csv','actual-cross-layer-counts.csv','target-probe.csv','target-cohort-membership.csv','rank-evidence.csv','sparse-rank-path.csv'):
        if (dest/name).exists():shutil.copyfile(dest/name,out/name)
    run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    if arm=='sparse':run.write(out/'sparse-manifest.json',run.read(folder/'sparse-manifest.json'))
    (out/'provenance.md').write_text('Actual static V3 control with exactly four independently fit-selected cross-rank pairs added to the verified '
        'rank-local map. Same capacity, original native request stream, actual map and all changed weight/scale shard copies verified. '
        'Native and original-rank mode keep the same map and no online updates. Actual native recorder capture of the ten fixed eight-request targeted cohorts occurs '
        'after the formal client timing, with real eight-rank raw routing validation and same fixed map. Original-rank path records actual '
        'direct versus reconstructed physical layers. Structural success does not waive output equality. Static diagnostic, no online AERO claim.\n'
        + ('The optimized sparse original-handle path and cached dummy are activated only on the four cross-rank layers; actual per-layer per-rank activation is audited.\n' if arm=='sparse' else ''))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','prepare-probes','prepare-sparse','native','original-rank','sparse','report'));p.add_argument('--root',type=Path,required=True);p.add_argument('--until');p.add_argument('--out',type=Path);p.add_argument('--arm',choices=('native','original-rank','sparse'));a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare(a.root)
    elif a.action=='prepare-probes':prepare_probes(a.root)
    elif a.action=='prepare-sparse':prepare_sparse(a.root)
    elif a.action=='report':report(a.root,a.arm,a.out)
    else:
        def interrupted(*_):raise TimeoutError('Few-cross control interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,a.action,run.deadline(a.until))
