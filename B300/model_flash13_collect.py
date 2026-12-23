"""Flash13 actual collection/window aggregation without planner search or migration."""
import argparse
import csv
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

import client
import engine
import modern
import run
from model_blocked_formal import assess as blocked_assess, paths as blocked_paths
from model_formal_arm_report import evidence, write_csv
from model_native_sampling_flash import active_sampling, sampling_rows
from v3_dual_canonical import probes


def paths(root,fused=False,layout=False):
    original,blocked,stream,domain=blocked_paths(root,'v41flash13')
    folder=blocked.with_name('v41flash-fixed-formal-13-prover-collect-layout-01' if layout else 'v41flash-fixed-formal-13-prover-collect-fused-01' if fused else 'v41flash-fixed-formal-13-prover-collect-01')
    return original,folder,stream


def patch(runtime,target):
    shutil.copytree(runtime,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    package=target/'sglang/srt/managers/pb_oeplb'
    controller=package/'controller.py'
    code=controller.read_text()
    start=code.index('        plan = None\n        if decision.should_plan and stats.eligible.any():',code.index('    def _evaluate_aero_window(self):'))
    finish=code.index('        self._clear_loads()',start)
    code=code[:start]+'''        plan = None
        logger.info("[AERO-LOCAL069-COLLECT] window=%d samples=%d state=%s would_plan=%d eligible=%d",
                    self.window_count, samples, decision.state, int(decision.should_plan), int(stats.eligible.sum()))
'''+code[finish:]
    compile(code,str(controller),'exec')
    controller.write_text(code)
    modern_source=package/'modern.py'
    code=modern_source.read_text()
    anchor='    ctrl = PBOEPLBController(cfg, proxy)'
    if code.count(anchor)!=1:
        raise ValueError('Unexpected modern controller source')
    code=code.replace(anchor,anchor+'\n    logger.info("[AERO-LOCAL069-COLLECT] search_disabled=1")')
    compile(code,str(modern_source),'exec')
    modern_source.write_text(code)
    return {p.name:run.sha(p) for p in (controller,modern_source)}


def patch_fused_counter(target):
    package=target/'sglang/srt/managers/pb_oeplb'
    source=package/'route_count.py'
    shutil.copyfile(run.HERE/'route_count.py',source)
    controller=package/'controller.py'
    code=controller.read_text()
    init='        self.cfg = cfg'
    if code.count(init)!=1:
        raise ValueError('Unexpected counter initialization anchor')
    code=code.replace(init,init+'''\n        self._fused_route_count = __import__('os').getenv("AERO_ROUTE_COUNT_TRITON") == "1"
        self._route_count_uses = [0, 0, 0]
        logger.info("[AERO-LOCAL070-COUNT] fused=%d", int(self._fused_route_count))''')
    old='''        flat = topk_ids.reshape(-1)
        mask = (flat >= 0) & (flat < self.num_physical_experts)
        target = self.load if self._padding_work is None else self._padding_work.current
        target[layer_id].scatter_add_(
            dim=0, index=flat.masked_fill(~mask, 0).long(), src=mask.long()
        )'''
    new='''        target = self.load if self._padding_work is None else self._padding_work.current
        if self._fused_route_count:
            from .route_count import fused_count
            used = fused_count(topk_ids, target[layer_id], self.num_physical_experts)
            self._route_count_uses[2 if not topk_ids.numel() else 0 if used else 1] += 1
        else:
            flat = topk_ids.reshape(-1)
            mask = (flat >= 0) & (flat < self.num_physical_experts)
            target[layer_id].scatter_add_(
                dim=0, index=flat.masked_fill(~mask, 0).long(), src=mask.long()
            )'''
    if code.count(old)!=1:
        raise ValueError('Unexpected physical expert recorder anchor')
    code=code.replace(old,new)
    anchor='        logger.info("[AERO-LOCAL069-COLLECT] window=%d samples=%d state=%s would_plan=%d eligible=%d",'
    if code.count(anchor)!=1:
        raise ValueError('Unexpected collection window anchor')
    code=code.replace(anchor,'''        if self._fused_route_count:
            logger.info("[AERO-LOCAL070-COUNT] window=%d fused=%d fallback=%d empty=%d",
                        self.window_count, *self._route_count_uses)
            self._route_count_uses = [0, 0, 0]
'''+anchor)
    compile(code,str(controller),'exec');controller.write_text(code)
    return {controller.name:run.sha(controller),source.name:run.sha(source)}


def counter_evidence(path):
    startup_ranks=set()
    rows=[]
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        if rank and '[AERO-LOCAL070-COUNT] fused=1' in line:
            startup_ranks.add(int(rank[1]))
        event=re.search(r'\[AERO-LOCAL070-COUNT\] window=(\d+) fused=(\d+) fallback=(\d+) empty=(\d+)',line)
        if rank and event:
            rows.append(dict(rank=int(rank[1]),window=int(event[1]),fused=int(event[2]),fallback=int(event[3]),empty=int(event[4])))
    return startup_ranks,rows


def startup(path):
    ranks=set()
    track=set()
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        if rank and '[AERO-LOCAL069-COLLECT] search_disabled=1' in line:
            ranks.add(int(rank[1]))
        if rank and '[AERO] TRACK: window=32 recovery=16 budget=32 min_swaps=8' in line:
            track.add(int(rank[1]))
    return ranks==track==set(range(8)) and active_sampling(path,'13')


def windows(path):
    rows=[]
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        m=re.search(r'\[AERO-LOCAL069-COLLECT\] window=(\d+) samples=(\d+) state=(\w+) would_plan=(\d+) eligible=(\d+)',line)
        if rank and m:
            rows.append(dict(rank=int(rank[1]),window=int(m[1]),samples=int(m[2]),state=m[3],would_plan=int(m[4]),eligible_layers=int(m[5])))
    return rows


def execute(root,end,fused=False,proof=None,layout=False):
    original,folder,stream=paths(root,fused,layout)
    if end-time.time()<8100:
        raise RuntimeError('Startup reserve reached')
    reference=original/'prover-aero'
    if not (reference/'done.json').is_file() or not run.read(original/'gate.json')['passed']:
        raise ValueError('Original Flash13 actual policy gate missing')
    launch=run.read(reference/'launch.json')
    cmd,flags=launch['argv'],launch['flags']
    config=client.prepare(stream)[1]
    if config['workload_sha256']!=launch['workload_sha256'] or flags.get('AERO_VERIFY_MIGRATION_BYTES')!='0' or flags.get('AERO_VERIFY_NATIVE_RANK')!='0':
        raise ValueError('Original frozen stream or formal hook differs')
    folder.mkdir(exist_ok=False)
    source=Path(flags['PYTHONPATH'])
    target=folder/'runtime'
    hashes=patch(source,target)
    if fused:
        with proof.open() as fp:
            rows=list(csv.DictReader(fp))
        if len(rows)!=1 or rows[0]['strict_pass']!='True':
            raise ValueError('Actual captured-ID fused counter proof did not pass')
        hashes.update(patch_fused_counter(target))
        flags['AERO_ROUTE_COUNT_TRITON']='1'
    if layout:
        if not run.read(proof)['passed']:
            raise ValueError('Actual DeepEP layout equality proof missing')
        from patch_deepep_layout_reuse import patch as reuse_patch
        hashes.update(reuse_patch(target))
        flags['AERO_DEEPEP_LAYOUT_COUNT']='1'
    flags['PYTHONPATH']=str(target)
    dest=folder/'collect';dest.mkdir()
    run.write(dest/'launch.json',launch)
    run.write(folder/'manifest.json',dict(model='v41flash',source=original.name,workload_sha256=config['workload_sha256'],
              source_launch_sha256=run.sha(reference/'launch.json'),source_sha256=hashes,
              initial_sample_interval=2,track_sample_interval=2,regular_window=32,recovery_window=16,
              planner_search_disabled=True,fused_route_counter=fused,deepep_layout_counter=layout,
              actual_counter_proof_sha256=run.sha(proof) if fused or layout else None))
    url=f'http://127.0.0.1:{cmd[cmd.index("--port")+1]}'
    run.event(folder,'starting',trial='collect')
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),dest/'server.log')
            if not startup(dest):
                raise RuntimeError('Missing actual all-rank collection-only startup')
            run.event(folder,'measuring',trial='collect')
            with (dest/'client.log').open('w') as fp:
                subprocess.run([sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                                '--concurrency','128','--probes','4','--out',str(dest),
                                '--reference',str(original/'prover-identity')],stdout=fp,stderr=subprocess.STDOUT,
                               check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc)
            run.write(dest/'audit.json',engine.audit(dest/'server.log','aero'))
    row,*_=assess(root,fused,layout)
    if not row['strict_pass']:
        raise RuntimeError('Collection-only actual output/route/zero-search gate failed')
    run.write(dest/'done.json',dict(completed=True))
    run.event(folder,'done',trial='collect')


def assess(root,fused=False,layout=False):
    original,folder,stream=paths(root,fused,layout)
    dest=folder/'collect'
    _,rows,ranks=blocked_assess(root,'v41flash13')
    summary=run.read(dest/'summary.json') if (dest/'summary.json').is_file() else {}
    audit=engine.audit(dest/'server.log','aero') if (dest/'server.log').is_file() else {}
    actual_ranks,rank_valid=evidence(dest,'identity')
    pool_keys=('dsv4_max_num_reqs','dsv4_full_logical_tokens','dsv4_swa_tokens','dsv4_c4_tokens',
               'dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state')
    pools={r['rank']:tuple(r[k] for k in pool_keys) for r in actual_ranks}
    same_pools=len(actual_ranks)==8 and all(r['dsv4_pool_events'] for r in actual_ranks) and all(
        pools=={r['rank']:tuple(r[k] for k in pool_keys) for r in ranks if r['arm']==arm}
        for arm in ('identity','repeat','aero','blocked'))
    exact={}
    complete=summary.get('completed')==4096 and not summary.get('errors')
    p90=''
    if complete:
        jobs,config=client.prepare(stream)
        records=[json.loads(line) for line in (dest/'requests.jsonl').open()]
        if len(records)!=4096 or summary['workload_sha256']!=config['workload_sha256'] or any(
                r['index']!=i or r['input_sha256']!=jobs[i][0]['input_sha256'] for i,r in enumerate(records)):
            raise ValueError('Wrong actual frozen stream')
        for arm in ('identity','repeat','aero'):
            ref=[json.loads(line) for line in (original/f'prover-{arm}/requests.jsonl').open()]
            exact[arm]=round(4096*client.agreement(records,ref))
        p90=sorted(r['ttft_ms'] for r in records)[math.ceil(.9*4096)-1]
    matches=probes(dest) is not None and probes(dest)==probes(original/'prover-identity')
    events=windows(dest) if (dest/'server.log').is_file() else []
    byrank=[[(r['window'],r['samples'],r['state'],r['would_plan'],r['eligible_layers']) for r in events if r['rank']==i]
            for i in range(8)]
    event_valid=bool(byrank[0] and all(r==byrank[0] for r in byrank) and any(r[3] for r in byrank[0]))
    effective=(dest/'server.log').is_file() and startup(dest)
    strict=bool(complete and summary.get('valid') and exact.get('identity')==exact.get('repeat')==exact.get('aero')==4096
                and matches and same_pools and rank_valid and effective and event_valid and audit.get('active')
                and audit.get('sampled_forwards',0)>0 and not any(audit.get(key) for key in
                   ('searches','candidate_checks','planned_pairs','issued_pairs','commits','committed_pairs','staging_skips')))
    count_rows=[]
    if fused and (dest/'server.log').is_file():
        startup_ranks,count_rows=counter_evidence(dest)
        strict=strict and startup_ranks==set(range(8)) and all(sum(r['fused'] for r in count_rows if r['rank']==i)>0 for i in range(8))
        strict=strict and all(len([r for r in count_rows if r['rank']==i])==len(byrank[0]) for i in range(8))
    row=dict(arm='collect_layout' if layout else 'collect_fused' if fused else 'collect',completed=summary.get('completed'),errors=summary.get('errors'),exact_identity=exact.get('identity'),
             exact_repeat=exact.get('repeat'),exact_aero=exact.get('aero'),serial_native_exact=matches,strict_pass=strict,
             actual_blocked_all_ranks=False,requests_per_s=summary.get('requests_per_s'),mean_ttft_ms=summary.get('mean_ttft_ms'),
             p90_ttft_ms=p90,route_samples=audit.get('sampled_forwards'),searches=audit.get('searches'),
             candidate_checks=audit.get('candidate_checks'),planned_pairs=audit.get('planned_pairs'),issued_pairs=audit.get('issued_pairs'),
             commits=audit.get('commits'),committed_pairs=audit.get('committed_pairs'),staging_skips=audit.get('staging_skips'),
             matched_dsv4_pools=same_pools,actual_collect_only_all_ranks=effective,actual_aggregation_windows=len(byrank[0]),
             matched_window_schedule_all_ranks=event_valid)
    for r in rows:
        r.update(actual_collect_only_all_ranks='',actual_aggregation_windows='',matched_window_schedule_all_ranks='')
    if fused:
        _,prior_rows,prior_ranks,_=assess(root,False)
        rows.append(prior_rows[-1])
        ranks.extend(r for r in prior_ranks if r['arm']=='collect')
        collect_pools={r['rank']:tuple(r[k] for k in pool_keys) for r in prior_ranks if r['arm']=='collect'}
        row['matched_dsv4_pools']=same_pools and pools==collect_pools
        row['strict_pass']=strict and row['matched_dsv4_pools']
        row.update(actual_fused_calls=sum(r['fused'] for r in count_rows),actual_fallback_calls=sum(r['fallback'] for r in count_rows),
                   actual_empty_calls=sum(r['empty'] for r in count_rows))
        for r in rows:
            r.update(actual_fused_calls='',actual_fallback_calls='',actual_empty_calls='')
    if layout:
        from model_flash_layout_count_policy import count_gate
        used,info=count_gate(dest)
        _,prior_rows,prior_ranks,_=assess(root,False)
        rows.append(prior_rows[-1])
        ranks.extend(r for r in prior_ranks if r['arm']=='collect')
        collect_pools={r['rank']:tuple(r[k] for k in pool_keys) for r in prior_ranks if r['arm']=='collect'}
        row['matched_dsv4_pools']=same_pools and pools==collect_pools
        row['strict_pass']=strict and used and row['matched_dsv4_pools']
        row.update(actual_layout_reuse=info['closed_window_reuse'],actual_layout_fallback=info['closed_window_fallback'])
        for r in rows:
            r.update(actual_layout_reuse='',actual_layout_fallback='')
    rows.append(row)
    ranks.extend(dict(arm=row['arm'],**r) for r in actual_ranks)
    return row,rows,ranks,events


def report(root,out,fused=False,layout=False):
    _,folder,_=paths(root,fused,layout)
    dest=folder/'collect'
    row,rows,ranks,events=assess(root,fused,layout)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'summary.csv',rows)
    write_csv(out/'rank-evidence.csv',ranks)
    write_csv(out/'collection-windows.csv',events)
    write_csv(out/'sampling-startup.csv',sampling_rows(dest))
    if fused:
        _,count_rows=counter_evidence(dest)
        write_csv(out/'counter-windows.csv',count_rows)
    if layout and (dest/'layout-count-runtime.csv').is_file():
        shutil.copyfile(dest/'layout-count-runtime.csv',out/'layout-count-runtime.csv')
    run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Flash13 same frozen Prover service, half sampling and 32/16-window variant. '
        'Route collection, raw/padded aggregation, headroom and scheduler-state evaluation remain active. '
        'Only swap-plan search and migration are disabled in the isolated controller. All-rank startup and '
        'matching actual window logs, nonzero collection and would-plan decisions, zero checks and transactions, '
        'exact ordered outputs, serial probes and equal DSV4 pools are required. Blocked13 performs actual '
        'search but cannot issue; true AERO13 issues real pairs. Measured state/count differences are preserved.\n')
    if layout:
        with (out/'provenance.md').open('a') as fp:
            fp.write('The optional exact DeepEP sender-count reuse is measured in the same collection-only controller. Actual reuse and fallback counts cover closed windows; the existing global padded aggregation remains active.\n')
    print(json.dumps(row))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--until')
    parser.add_argument('--out',type=Path)
    counter=parser.add_mutually_exclusive_group()
    counter.add_argument('--fused-counter',action='store_true')
    counter.add_argument('--layout-counter',action='store_true')
    parser.add_argument('--proof',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    if args.action=='report':
        report(args.root,args.out,args.fused_counter,args.layout_counter)
    else:
        def interrupted(*_):
            raise TimeoutError('Collection-only arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        execute(args.root,run.deadline(args.until),args.fused_counter,args.proof,args.layout_counter)
