"""Legacy V3 persistent candidate pool, keeping the 09 budget and global scheduler."""
import argparse
import csv
import json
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
import model_sparse_handle_service as service
from model_commit_progress import commit_bounds
from model_formal_arm_report import evidence, write_csv
import patch_active_layer_history as history
import run

POOL=(13,16,21,24,26,28,45,47)
CAPACITY=1767232


def configure():
    service.CASES['v3']=('03','10','v3-rank-exact-cohort-runtime-03','09','prover')


def prepare(root,proof):
    _,original,folder,_,prior=service.paths(root,'v3')
    replay=run.read(proof)
    if tuple(replay['physical_layer_ids'])!=POOL or replay['dense_offset']!=3 or replay['budget']!=300:
        raise ValueError('Wrong frozen physical-layer replay proof')
    if not run.read(prior/'gate.json')['passed']:
        raise ValueError('Prior V3 fixed gate did not pass')
    path=prior/'prover-aero'
    if not (path/'done.json').is_file() or run.read(path/'summary.json')['reference_match_rate']!=1:
        raise ValueError('Missing actual exact V309 Prover reference')
    ranks,_=evidence(path,'aero')
    if len(ranks)!=8 or any(r['kv_tokens']!=CAPACITY for r in ranks):
        raise ValueError('Prior V3 actual capacity differs')
    cfg=run.read(prior/'cohorts.json')
    service.reference_controls(original,cfg)
    folder.mkdir(exist_ok=False)
    run.write(folder/'cohorts.json',cfg)
    digests={}
    for runtime in ('fixed-runtime','formal-runtime'):
        target=folder/runtime
        shutil.copytree(prior/runtime,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
        controller=target/'sglang/srt/managers/pb_oeplb/controller.py'
        if controller.is_symlink():
            raise ValueError('Legacy candidate controller must be isolated')
        source=controller.read_text()
        old='            plan = build_swap_plan(work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)'
        if source.count(old)!=1:
            raise ValueError('Legacy full-layer planner anchor differs')
        new=f'''            # Physical indices include the three dense layers. Only planner candidates change.
            if work.shape[0] != 61 or mapping.shape[0] != 61:
                raise RuntimeError("V3 full physical-layer indexing changed")
            eligible = [i for i in {POOL!r} if stats.eligible[i]]
            restricted_work = work.copy()
            restricted_work[:] = 0
            restricted_work[eligible] = work[eligible]
            plan = build_swap_plan(restricted_work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)
            if self._rank == 0:
                logger.info("[AERO-LOCAL072-V3-PLAN] window=%d planned=%s", self.window_count,
                            ",".join(map(str, sorted({{op.layer_id for op in plan.swaps}}))))'''
        source=source.replace(old,new)
        anchor='                        cfg.regular_window, cfg.recovery_window, cfg.max_total_ops, cfg.min_swap_ops)'
        if source.count(anchor)!=1:
            raise ValueError('Legacy AERO scheduler startup anchor differs')
        source=source.replace(anchor,anchor+'\n            logger.info("[AERO-LOCAL072-V3-POOL] layers=13 16 21 24 26 28 45 47")')
        compile(source,str(controller),'exec')
        controller.write_text(source)
        history.patch(controller)
        digests[runtime]=run.sha(controller)
    manifest=run.read(prior/'manifest.json')
    manifest.update(persistent_layer_pool=list(POOL),formal_reference=prior.name,planner_budget=300,
                    regular_window=16,recovery_window=8,physical_layer_count=61,dense_layers=3,
                    replay_sha256=run.sha(proof),persistent_pool_controller_sha256=digests,
                    formal_matched_kv_tokens=CAPACITY,active_layer_history=True)
    run.write(folder/'manifest.json',manifest)


def placement_gate(path):
    startups,config,planned=set(),set(),[]
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        if not rank:
            continue
        if '[AERO-LOCAL072-V3-POOL] layers='+' '.join(map(str,POOL)) in line:
            startups.add(int(rank[1]))
        if '[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8' in line:
            config.add(int(rank[1]))
        if match:=re.search(r'\[AERO-LOCAL072-V3-PLAN\] window=(\d+) planned=([\d,]*)$',line.rstrip()):
            planned.append(set(map(int,match[2].split(','))) if match[2] else set())
    active,rows=service.activation(path,'optimized')
    actual_layers=set().union(*(set(map(int,r['layer_ids'].split())) for r in rows))
    verified,maps=history.audit(path,set(POOL))
    audit=engine.audit(path/'server.log','aero')
    passed=bool(startups==config==set(range(8)) and planned and all(p.issubset(POOL) for p in planned)
                and active and actual_layers.issubset(POOL) and verified and audit['commits']
                and not audit['staging_skips'] and audit['sampled_forwards'] and audit['searches'])
    run.write(path/'persistent-pool-gate.json',dict(passed=passed,actual_startup_ranks=len(startups),
             actual_original_scheduler_config_ranks=len(config),actual_map_history_verified=verified,
             actual_map_commits=len(maps),maximum_active_layers=max((r['active_layers'] for r in maps),default=None),
             actual_sparse_layers=sorted(actual_layers),actual_planned_windows=len(planned)))
    return passed


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').open()]


def exact_pair(path, references):
    actual=records(path)
    return len(actual)==4096 and not any('error' in r for r in actual) and all(
        len(ref)==4096 and client.agreement(actual,ref)==1 and service.probes(path)==service.probes(reference)
        and service.probes(path) is not None for reference in references for ref in (records(reference),))


def formal_gate(folder):
    path=folder/'prover-aero'
    summary=run.read(path/'summary.json')
    ranks,rank_ok=evidence(path,'aero')
    same=len(ranks)==8 and all(r['kv_tokens']==CAPACITY for r in ranks)
    exact=exact_pair(path,[folder/'prover-identity',folder/'prover-repeat'])
    bounds=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
    timed=[c for c in bounds if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
    passed=bool(same and exact and rank_ok and timed and run.read(path/'persistent-pool-gate.json')['passed'])
    run.write(path/'persistent-formal-gate.json',dict(passed=passed,actual_same_09_capacity=same,
              exact_to_both_native_references=exact,actual_rank_transaction_proof=rank_ok,
              definitely_timed_commits=len(timed),definitely_timed_pairs=sum(c[1] for c in timed),
              first_commit_lower_s=bounds[0][3] if bounds else None,first_commit_upper_s=bounds[0][4] if bounds else None))
    return passed


def matched_native(root,end):
    private,_,folder,_,prior=service.paths(root,'v3')
    if not run.read(folder/'prover-aero/persistent-formal-gate.json')['passed']:
        raise ValueError('Candidate formal gate failed')
    dest=folder/'prover-matched-native';dest.mkdir(exist_ok=False)
    launch=run.read(prior/'prover-repeat/launch.json')
    cmd,flags=launch['argv'],launch['flags']
    if '--max-total-tokens' in cmd:
        cmd[cmd.index('--max-total-tokens')+1]=str(CAPACITY)
    else:
        cmd.extend(('--max-total-tokens',str(CAPACITY)))
    flags.update(PYTHONPATH=str(folder/'formal-runtime'),AERO_SPARSE_NATIVE_HANDLE='optimized')
    if flags.get('AERO_CANONICAL_MOE_SUM')!='1' or flags.get('AERO_NATIVE_RANK_REDUCE')!='1':
        raise ValueError('Matched control must retain canonical original-rank path')
    stream=private/'v3-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256']!=launch['workload_sha256']:
        raise ValueError('Matched native workload differs')
    run.write(dest/'launch.json',launch)
    run.event(folder,'starting',trial='prover-matched-native')
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}"
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,(root/'models/v3').resolve(),dest/'server.log',min(end-2700,time.time()+480))
            run.event(folder,'measuring',trial='prover-matched-native')
            with (dest/'client.log').open('w') as fp:
                subprocess.run([sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                    '--concurrency','128','--probes','4','--out',str(dest),'--reference',str(folder/'prover-identity')],
                    stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc)
            run.write(dest/'audit.json',engine.audit(dest/'server.log','identity'))
    ranks,rank_ok=evidence(dest,'identity')
    audit=run.read(dest/'audit.json')
    active,_=service.activation(dest,'optimized')
    passed=bool(len(ranks)==8 and all(r['kv_tokens']==CAPACITY for r in ranks) and rank_ok and not active
                and audit['active'] and not audit['commits'] and not audit['issued_pairs']
                and exact_pair(dest,[folder/'prover-identity',folder/'prover-repeat',folder/'prover-aero']))
    run.write(dest/'gate.json',dict(passed=passed,actual_capacity_tokens=[r['kv_tokens'] for r in ranks],
                                  actual_commits=audit['commits'],native_canonical_one_original_rank_one=True))
    if not passed:
        raise RuntimeError('Matched native capacity/output gate failed')
    run.write(dest/'done.json',dict(completed=True));run.event(folder,'done',trial='prover-matched-native')


def report(root,action,out):
    _,_,folder,_,_=service.paths(root,'v3')
    if action=='report-fixed':
        service.report_fixed(root,'v3',out);path=folder/'aero'
    elif action=='report':
        service.report_formal(root,'v3','prover','aero',out);path=folder/'prover-aero'
        if not (path/'persistent-formal-gate.json').exists() or not run.read(path/'persistent-formal-gate.json')['passed']:
            with (out/'summary.csv').open() as fp:
                rows=list(csv.DictReader(fp))
            for row in rows:
                row.update(scope='diagnostic',validated_requests_per_s='')
            write_csv(out/'summary.csv',rows)
    else:
        path=folder/'prover-matched-native';out.mkdir(parents=True,exist_ok=False)
        ranks,_=evidence(path,'identity');write_csv(out/'rank-evidence.csv',ranks)
        if (path/'summary.json').is_file():
            summary=run.read(path/'summary.json')
            row={k:summary.get(k) for k in ('completed','errors','requests_per_s','duration_s','mean_ttft_ms','reference_match_rate')}
            gate=run.read(path/'gate.json') if (path/'gate.json').is_file() else {}
            row.update(scope='validated_native_control' if gate.get('passed') else 'diagnostic',
                       canonical=1,original_rank=1,exact_to_live_aero=None,exact_to_native_identity=None,
                       exact_to_native_repeat=None,serial_exact=None)
            if summary.get('completed')==4096 and summary.get('errors')==0:
                actual=records(path)
                refs=[records(folder/f'prover-{arm}') for arm in ('identity','repeat','aero')]
                row.update(exact_to_native_identity=round(4096*client.agreement(actual,refs[0])),
                           exact_to_native_repeat=round(4096*client.agreement(actual,refs[1])),
                           exact_to_live_aero=round(4096*client.agreement(actual,refs[2])),
                           serial_exact=all(service.probes(path)==service.probes(folder/f'prover-{arm}') for arm in ('identity','repeat','aero')))
                differences=[]
                for i,(a,b,c,d) in enumerate(zip(actual,*refs)):
                    if len({r['output_sha256'] for r in (a,b,c,d)})!=1:
                        differences.append(dict(index=i,matched_native_exact_identity=a['output_sha256']==b['output_sha256'],
                             matched_native_exact_repeat=a['output_sha256']==c['output_sha256'],
                             matched_native_exact_live_aero=a['output_sha256']==d['output_sha256'],
                             start_s=a['start_s'],completion_s=a['end_s']))
                write_csv(out/'mismatch-positions.csv',differences)
            write_csv(out/'summary.csv',[row])
        if (path/'gate.json').is_file():
            shutil.copyfile(path/'gate.json',out/'gate.json')
        (out/'provenance.md').write_text('Actual unmigrated same-capacity V3 canonical=1 original-rank=1 control, same isolated legacy runtime and frozen Prover stream. Exactness to both prior references and the new live AERO arm is independently checked.\n')
    for name in ('persistent-pool-gate.json','persistent-formal-gate.json','active-layer-history.csv'):
        if (path/name).is_file():
            shutil.copyfile(path/name,out/name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','fixed','formal','matched-native','report-fixed','report','report-native'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--proof',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--until')
    args=p.parse_args();os.umask(0o077);configure()
    _,_,folder,_,_=service.paths(args.root,'v3')
    if args.action=='prepare':
        prepare(args.root,args.proof)
    elif args.action.startswith('report'):
        report(args.root,args.action,args.out)
    else:
        def interrupted(*_):
            raise TimeoutError('V3 persistent arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        end=run.deadline(args.until)
        if end-time.time()<8100:
            raise RuntimeError('Startup reserve reached')
        if args.action=='matched-native':
            matched_native(args.root,end)
        elif args.action=='fixed':
            try:
                service.fixed(args.root,'v3',end)
            finally:
                if (folder/'aero/server.log').is_file():
                    passed=placement_gate(folder/'aero')
                    if (folder/'gate.json').is_file():
                        gate=run.read(folder/'gate.json');gate.update(passed=bool(gate['passed'] and passed),persistent_pool_verified=passed);run.write(folder/'gate.json',gate)
            if not run.read(folder/'gate.json')['passed']:
                raise RuntimeError('V3 fixed persistent gate failed')
        else:
            try:
                service.formal(args.root,'v3','prover',end,max_total_tokens=CAPACITY)
            finally:
                if (folder/'prover-aero/server.log').is_file():
                    placement_gate(folder/'prover-aero')
            if not formal_gate(folder):
                raise RuntimeError('V3 persistent formal gate failed')
