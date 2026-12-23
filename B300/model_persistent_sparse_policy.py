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
import client
import json
import patch_active_layer_history as history
import run
import model_sparse_handle_service as service
import model_bounded_sparse_flash as bounded
from model_formal_arm_report import evidence, write_csv
from model_commit_progress import commit_bounds


def configure(mid,cap=8):
    if mid=='v41flash':
        service.CASES[mid]=('08','18' if cap==4 else '17','v41flash-rank-exact-cohort-runtime-08',
                            '17' if cap==4 else '16','book')
    else:
        service.CASES[mid]=('03','09','glm53-rank-exact-cohort-runtime-03','08','prover')


def prepare(root,mid,proof,cap=8):
    _,original,folder,_,previous=service.paths(root,mid)
    if not run.read(previous/'gate.json')['passed']:
        raise ValueError('Prior bounded sparse fixed gate missing')
    for domain in (('book',) if cap==4 else ('prover','book')):
        path=previous/f'{domain}-aero'
        summary=run.read(path/'summary.json')
        if not (path/'done.json').exists() or summary.get('completed')!=4096 or not run.read(path/'bounded-policy-gate.json')['passed']:
            raise ValueError('Prior bounded formal arm evidence missing')
        if cap==4 and not (run.read(path/'persistent-pool-gate.json')['passed'] and
                          run.read(path/'persistent-formal-gate.json')['passed']):
            raise ValueError('Prior eight-layer formal gate failed')
        if mid=='v41flash' and summary['reference_match_rate']!=1:
            raise ValueError('Prior Flash bounded arm did not pass exact output gate')
    candidates=[p for p in run.read(proof)['pools'] if p['model']==mid and p['persistent_layer_cap']==cap]
    if len(candidates)!=1:
        raise ValueError('Missing independent shared layer selection')
    pool=tuple(candidates[0]['physical_layer_ids'])
    if len(set(pool))!=cap:
        raise ValueError('Fixed layer pool size does not match independent fit selection')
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
        if cap==4:
            previous_pool=tuple(run.read(previous/'manifest.json')['persistent_layer_pool'])
            old=old[:-1]+f' and i in {previous_pool!r}]'
        if code.count(old)!=1:
            raise ValueError('Unexpected per-window cap controller source')
        code=code.replace(old,f'            eligible = [i for i, allowed in enumerate(stats.eligible) if allowed and i in {pool!r}]')
        if cap==4:
            code,n=re.subn(r'(logger.info\("\[AERO-LOCAL069-POOL\] layers=%s", ")[\d ]+("\))',
                           lambda m:m[1]+' '.join(map(str,pool))+m[2],code)
            if n!=1:
                raise ValueError('Expected prior persistent pool startup')
        anchor='                            cfg.regular_window, cfg.recovery_window)'
        if code.count(anchor)!=1:
            raise ValueError('Unexpected sampling startup source')
        if cap==8:
            code=code.replace(anchor,anchor+'\n                logger.info("[AERO-LOCAL069-POOL] layers=%s", "'+' '.join(map(str,pool))+'")')
        compile(code,str(controller),'exec')
        controller.write_text(code)
        history.patch(controller)
        hashes[runtime]=run.sha(controller)
    manifest=run.read(previous/'manifest.json')
    manifest.update(persistent_layer_pool=list(pool),persistent_pool_proof_sha256=run.sha(proof),
                    persistent_pool_controller_sha256=hashes,formal_reference=previous.name,active_layer_history=True)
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
    history_pass,history_rows=history.audit(path,allowed)
    passed=bool(history_pass and policy_pass and active and set(startups)==set(range(8)) and all(v==allowed for v in startups.values())
                and actual_layers.issubset(allowed) and all(set(map(int,r['selected_ids'].split())).issubset(allowed)
                and set(map(int,r['planned_ids'].split())).issubset(allowed) for r in planned))
    run.write(path/'persistent-pool-gate.json',dict(passed=passed,allowed_layers=sorted(allowed),
              actual_sparse_layers=sorted(actual_layers),actual_startup_ranks=len(startups),
              actual_map_history_verified=history_pass,actual_map_commits=len(history_rows),
              maximum_active_layers=max((r['active_layers'] for r in history_rows),default=None)))
    return passed


def formal_gate(path, folder, prior, domain, mid):
    """Flash comparisons must have exact output and a matched native Repeat pool."""
    if mid!='v41flash':
        return True
    keys=('kv_tokens','dsv4_max_num_reqs','dsv4_full_logical_tokens','dsv4_swa_tokens',
          'dsv4_c4_tokens','dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state')
    def allocation(p,method):
        ranks,_=evidence(p,method)
        if len(ranks)!=8 or not all(r['dsv4_pool_events'] for r in ranks):
            return None
        return {r['rank']:tuple(r[k] for k in keys) for r in ranks}
    native=folder/f'{domain}-repeat'
    prior_path=prior/f'{domain}-aero'
    actual=allocation(path,'aero')
    same_native=actual is not None and actual==allocation(native,'identity')
    same_prior=actual is not None and actual==allocation(prior_path,'aero')
    records=lambda p:[json.loads(line) for line in (p/'requests.jsonl').open()]
    obs,ref=records(path),records(native)
    exact=(len(obs)==len(ref)==4096 and not any('error' in r for r in obs+ref)
           and client.agreement(obs,ref)==1 and run.read(path/'summary.json')['reference_match_rate']==1
           and service.probes(path)==service.probes(native) and service.probes(path) is not None)
    summary=run.read(path/'summary.json')
    commits=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
    timed=[c for c in commits if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
    _,rank_proof=evidence(path,'aero')
    result=dict(passed=bool(same_native and same_prior and exact and timed and rank_proof),
                same_native_repeat_pool=same_native,same_prior_policy_pool=same_prior,
                exact_to_both_native_controls=exact,definitely_timed_commits=len(timed),all_rank_transaction_proof=rank_proof)
    run.write(path/'persistent-formal-gate.json',result)
    return result['passed']


def report(root,mid,domain,out):
    _,_,folder,_,_=service.paths(root,mid)
    bounded.report(root,domain,out,mid)
    path=folder/('aero' if domain is None else f'{domain}-aero')
    if (path/'persistent-pool-gate.json').is_file():
        shutil.copyfile(path/'persistent-pool-gate.json',out/'persistent-pool-gate.json')
        if domain and (not run.read(path/'persistent-pool-gate.json')['passed'] or
                       mid=='v41flash' and (not (path/'persistent-formal-gate.json').exists() or
                                            not run.read(path/'persistent-formal-gate.json')['passed'])):
            with (out/'summary.csv').open() as fp:
                rows=list(csv.DictReader(fp))
            for row in rows:
                row.update(scope='diagnostic',validated_requests_per_s='')
            write_csv(out/'summary.csv',rows)
    for name in ('active-layer-history.csv','persistent-formal-gate.json'):
        if (path/name).is_file():
            shutil.copyfile(path/name,out/name)
    with (out/'provenance.md').open('a') as fp:
        fp.write('The independent shared layer pool is fit-selected jointly from the two calibration '
                 'domains, frozen before test, and applied throughout the actual service. All selected, planned '
                 'and actually sparse layers must remain in the same pool. Every live published mapping is audited '
                 'independently from the actual rank-zero snapshot and all-rank digests. The preceding bounded policy selected '
                 'up to eight layers per window and could accumulate more changed layers across windows. '
                 'This candidate isolates the persistent restriction while keeping its count exchange, '
                 'budget, cadence and native reference protocol.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','fixed','formal','report-fixed','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--model',required=True,choices=('v41flash','glm53'))
    parser.add_argument('--proof',type=Path)
    parser.add_argument('--cap',type=int,choices=(4,8),default=8)
    parser.add_argument('--domain',choices=('prover','book'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--until')
    args=parser.parse_args()
    os.umask(0o077)
    if args.cap==4 and args.model!='v41flash':
        parser.error('Four-layer ablation is Flash-only')
    configure(args.model,args.cap)
    _,_,folder,_,prior=service.paths(args.root,args.model)
    if args.action=='prepare':
        prepare(args.root,args.model,args.proof,args.cap)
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
        if args.action=='formal' and not formal_gate(path,folder,prior,args.domain,args.model):
            raise RuntimeError('Actual matched-pool output gate failed')
