"""Independent fixed candidate layer pool to limit cumulative sparse reconstruction."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import signal
import time

import engine
import run
import model_sparse_handle_service as service
import model_bounded_sparse_flash as bounded
from model_formal_arm_report import write_csv


def configure(mid):
    if mid=='v41flash':
        service.CASES[mid]=('08','17','v41flash-rank-exact-cohort-runtime-08','16','book')
    else:
        service.CASES[mid]=('03','09','glm53-rank-exact-cohort-runtime-03','08','prover')


def prepare(root,mid,proof):
    _,original,folder,_,previous=service.paths(root,mid)
    if not run.read(previous/'gate.json')['passed']:
        raise ValueError('Prior bounded sparse fixed gate missing')
    for domain in ('prover','book'):
        path=previous/f'{domain}-aero'
        summary=run.read(path/'summary.json')
        if not (path/'done.json').exists() or summary.get('completed')!=4096 or not run.read(path/'bounded-policy-gate.json')['passed']:
            raise ValueError('Prior bounded formal arm evidence missing')
        if mid=='v41flash' and summary['reference_match_rate']!=1:
            raise ValueError('Prior Flash bounded arm did not pass exact output gate')
    candidates=[p for p in run.read(proof)['pools'] if p['model']==mid and p['persistent_layer_cap']==8]
    if len(candidates)!=1:
        raise ValueError('Missing independent shared layer selection')
    pool=tuple(candidates[0]['physical_layer_ids'])
    if len(set(pool))!=8:
        raise ValueError('Fixed layer pool must contain eight distinct physical layers')
    config=run.read(previous/'cohorts.json')
    service.reference_controls(original,config)
    folder.mkdir(exist_ok=False)
    run.write(folder/'cohorts.json',config)
    hashes={}
    for runtime in ('fixed-runtime','formal-runtime'):
        target=folder/runtime
        shutil.copytree(previous/runtime,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
        controller=target/'sglang/srt/managers/pb_oeplb/controller.py'
        if controller.is_symlink():
            raise ValueError('Controller must remain isolated')
        code=controller.read_text()
        old='            eligible = [i for i, allowed in enumerate(stats.eligible) if allowed]'
        if code.count(old)!=1:
            raise ValueError('Unexpected per-window cap controller source')
        code=code.replace(old,f'            eligible = [i for i, allowed in enumerate(stats.eligible) if allowed and i in {pool!r}]')
        anchor='                            cfg.regular_window, cfg.recovery_window)'
        if code.count(anchor)!=1:
            raise ValueError('Unexpected sampling startup source')
        code=code.replace(anchor,anchor+'\n                logger.info("[AERO-LOCAL069-POOL] layers=%s", "'+' '.join(map(str,pool))+'")')
        compile(code,str(controller),'exec')
        controller.write_text(code)
        hashes[runtime]=run.sha(controller)
    manifest=run.read(previous/'manifest.json')
    manifest.update(persistent_layer_pool=list(pool),persistent_pool_proof_sha256=run.sha(proof),
                    persistent_pool_controller_sha256=hashes,formal_reference=previous.name)
    run.write(folder/'manifest.json',manifest)


def persistent_gate(path,pool,mode):
    policy_pass=bounded.policy(path)
    allowed=set(pool)
    startups={}
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        event=re.search(r'\[AERO-LOCAL069-POOL\] layers=(.*)$',line)
        if rank and event:
            startups[int(rank[1])]=set(map(int,event[1].split()))
    active,rows=service.activation(path,mode)
    actual_layers=set().union(*(set(map(int,r['layer_ids'].split())) for r in rows))
    planned=bounded.cap_evidence(path)
    passed=bool(policy_pass and active and set(startups)==set(range(8)) and all(v==allowed for v in startups.values())
                and actual_layers.issubset(allowed) and all(set(map(int,r['selected_ids'].split())).issubset(allowed)
                and set(map(int,r['planned_ids'].split())).issubset(allowed) for r in planned))
    run.write(path/'persistent-pool-gate.json',dict(passed=passed,allowed_layers=sorted(allowed),
              actual_sparse_layers=sorted(actual_layers),actual_startup_ranks=len(startups)))
    return passed


def report(root,mid,domain,out):
    _,_,folder,_,_=service.paths(root,mid)
    bounded.report(root,domain,out,mid)
    path=folder/('aero' if domain is None else f'{domain}-aero')
    if (path/'persistent-pool-gate.json').is_file():
        shutil.copyfile(path/'persistent-pool-gate.json',out/'persistent-pool-gate.json')
        if domain and not run.read(path/'persistent-pool-gate.json')['passed']:
            with (out/'summary.csv').open() as fp:
                rows=list(csv.DictReader(fp))
            for row in rows:
                row.update(scope='diagnostic',validated_requests_per_s='')
            write_csv(out/'summary.csv',rows)
    with (out/'provenance.md').open('a') as fp:
        fp.write('The independent shared eight-layer pool is fit-selected jointly from the two calibration '
                 'domains, frozen before test, and applied throughout the actual service. All selected, planned '
                 'and actually sparse layers must remain in the same pool. The preceding bounded policy selected '
                 'up to eight layers per window and could accumulate more changed layers across windows. '
                 'This candidate isolates the persistent restriction while keeping its count exchange, '
                 'budget, cadence and native reference protocol.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','fixed','formal','report-fixed','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--model',required=True,choices=('v41flash','glm53'))
    parser.add_argument('--proof',type=Path)
    parser.add_argument('--domain',choices=('prover','book'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--until')
    args=parser.parse_args()
    os.umask(0o077)
    configure(args.model)
    _,_,folder,_,_=service.paths(args.root,args.model)
    if args.action=='prepare':
        prepare(args.root,args.model,args.proof)
    elif args.action in ('report-fixed','report'):
        report(args.root,args.model,args.domain if args.action=='report' else None,args.out)
    else:
        def interrupted(*_):
            raise TimeoutError('Persistent pool arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        end=run.deadline(args.until)
        if end-time.time()<8100:
            raise RuntimeError('Startup reserve reached')
        manifest=run.read(folder/'manifest.json')
        path=folder/('aero' if args.action=='fixed' else f'{args.domain}-aero')
        try:
            if args.action=='fixed':
                service.fixed(args.root,args.model,end)
            else:
                service.formal(args.root,args.model,args.domain,end)
        finally:
            if (path/'server.log').is_file():
                passed=persistent_gate(path,manifest['persistent_layer_pool'],manifest['mode'])
                if args.action=='fixed' and (folder/'gate.json').is_file():
                    gate=run.read(folder/'gate.json')
                    gate.update(passed=gate['passed'] and passed,persistent_pool_verified=passed)
                    run.write(folder/'gate.json',gate)
        if not run.read(path/'persistent-pool-gate.json')['passed']:
            raise RuntimeError('Actual persistent layer pool gate failed')
