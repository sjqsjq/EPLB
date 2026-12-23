"""Isolated Flash13 native reuse of verified DeepEP raw sender counts."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import signal
import time
from types import SimpleNamespace

import client
import engine
from model_commit_progress import commit_bounds
from model_fixed_cohort import one_arm
from model_flash_long_window import capacity
from model_formal_arm_report import evidence,report as formal_report,write_csv
from model_native_budget_flash import fixed_gate,formal,report_fixed
from model_native_sampling_flash import active_sampling
import patch_active_layer_history as history
import patch_deepep_layout_reuse as reuse
import run
from v3_dual_canonical import probes

SESSION='20'
FLAGS={'AERO_DEEPEP_LAYOUT_COUNT':'1'}


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v41flash-fixed-cohort-07',private/'v41flash-fixed-cohort-13',private/f'v41flash-fixed-cohort-{SESSION}'


def prepare(root,proof):
    _,_,prior,folder=paths(root)
    evidence_gate=run.read(proof)
    if not evidence_gate['passed'] or evidence_gate['actual_complete_forward_layers']!=360 or evidence_gate['actual_commits']==0:
        raise ValueError('Actual DeepEP sender/padded count proof missing')
    if not run.read(prior/'gate.json')['passed'] or not (prior/'prover-aero/done.json').is_file():
        raise ValueError('Actual native Flash13 reference gate missing')
    folder.mkdir(exist_ok=False);shutil.copyfile(prior/'cohorts.json',folder/'cohorts.json')
    hashes={}
    for runtime in ('fixed-runtime','formal-runtime'):
        target=folder/runtime
        shutil.copytree(prior/runtime,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
        hashes[runtime]=reuse.patch(target)
        controller=target/'sglang/srt/managers/pb_oeplb/controller.py'
        history.patch(controller);hashes[runtime]['controller.py']=run.sha(controller)
    manifest=run.read(prior/'manifest.json')
    manifest.update(layout_count_proof_sha256=run.sha(proof),layout_count_runtime_hashes=hashes,
                    previous_policy='v41flash-fixed-cohort-13',raw_layout_reuse=True,active_layer_history=True)
    run.write(folder/'manifest.json',manifest)


def count_gate(path):
    ranks=set();rows=[];last={}
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        if not rank:continue
        r=int(rank[1])
        if '[AERO-LOCAL073-LAYOUT] enabled=1' in line:ranks.add(r)
        if match:=re.search(r'\[AERO-LOCAL073-LAYOUT\] window=(\d+) reused=(\d+) fallback=(\d+)',line):
            window,used,fallback=map(int,match.groups());rows.append(dict(rank=r,window=window,cumulative_reuse=used,cumulative_fallback=fallback))
            last[r]=(used,fallback)
    if rows:write_csv(path/'layout-count-runtime.csv',rows)
    if not rows:return False,dict(actual_startup_ranks=len(ranks),closed_window_reuse=0,closed_window_fallback=0)
    groups={w:[r for r in rows if r['window']==w] for w in {r['window'] for r in rows}}
    complete=all(len(g)==8 and {r['rank'] for r in g}==set(range(8)) for g in groups.values())
    return ranks==set(last)==set(range(8)) and complete and sum(v[0] for v in last.values())>0,dict(
             actual_startup_ranks=len(ranks),actual_closed_windows=len(groups),closed_window_reuse=sum(v[0] for v in last.values()),
             closed_window_fallback=sum(v[1] for v in last.values()))


def gate(root,formal_arm):
    _,_,previous,folder=paths(root);path=folder/('prover-aero' if formal_arm else 'aero')
    active,counts=count_gate(path);maps_ok,maps=history.audit(path,set(range(40)))
    passed=bool(active and maps_ok and active_sampling(path,'13'))
    result=dict(passed=passed,actual_published_maps_verified=maps_ok,actual_map_commits=len(maps),**counts)
    if formal_arm:
        audit=engine.audit(path/'server.log','aero');_,rank_ok=evidence(path,'aero');summary=run.read(path/'summary.json')
        timed=[c for c in commit_bounds(path/'server.log',summary['start_unix_ns']/1e9) if c[3]>=0 and c[4]<=summary['duration_s']]
        actual_capacity=capacity(path,'aero');previous_capacity=capacity(previous/'prover-aero','aero')
        paths_ref=[folder/'prover-identity',folder/'prover-repeat']
        def records(p):return [json.loads(line) for line in (p/'requests.jsonl').open()]
        obs=records(path)
        exact=len(obs)==4096 and all(client.agreement(obs,records(r))==1 and probes(path)==probes(r) and probes(path) is not None for r in paths_ref)
        same=actual_capacity is not None and actual_capacity==previous_capacity==capacity(paths_ref[0],'identity')
        passed=bool(passed and exact and same and timed and rank_ok and not audit['staging_skips'])
        result.update(passed=passed,actual_exact_both_native=exact,actual_same_13_and_identity_pool=same,
                      definitely_timed_commits=len(timed),definitely_timed_pairs=sum(c[1] for c in timed),all_rank_transaction_proof=rank_ok)
    run.write(path/'layout-count-gate.json',result)
    return passed


def report(root,formal_arm,out):
    _,_,_,folder=paths(root);path=folder/('prover-aero' if formal_arm else 'aero')
    if formal_arm:
        formal_report(root,'v41flash',SESSION,'prover','aero',out)
        if not (path/'layout-count-gate.json').is_file() or not run.read(path/'layout-count-gate.json')['passed']:
            with (out/'summary.csv').open() as fp:rows=list(csv.DictReader(fp))
            for row in rows:row.update(scope='diagnostic',validated_requests_per_s='')
            write_csv(out/'summary.csv',rows)
    else:report_fixed(folder,out)
    for name in ('layout-count-gate.json','layout-count-runtime.csv','active-layer-history.csv'):
        if (path/name).is_file():shutil.copyfile(path/name,out/name)
    with (out/'provenance.md').open('a') as fp:
        fp.write('Actual native Flash13 policy with optional reuse of verified exact DeepEP sender layout counts. '
                 'Only full valid sampled physical dispatches use the existing sender layout following the existing '
                 'normal dispatch event wait. Original scatter fallback remains available. Per-forward global SUM, '
                 '128-row alignment and scheduler settings are unchanged. Counts cover completed logged windows; '
                 'the tail after the last window is excluded from reuse counters. Actual output, migration and same-pool gates remain.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','fixed','formal','report-fixed','report'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--proof',type=Path);p.add_argument('--out',type=Path);p.add_argument('--until')
    a=p.parse_args();os.umask(0o077);private,original,_,folder=paths(a.root)
    if a.action=='prepare':prepare(a.root,a.proof)
    elif a.action.startswith('report'):report(a.root,a.action=='report',a.out)
    else:
        def interrupted(*_):raise TimeoutError('Flash layout reuse interrupted')
        signal.signal(signal.SIGTERM,interrupted);end=run.deadline(a.until)
        if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
        if a.action=='fixed':
            config=run.read(folder/'cohorts.json');args=SimpleNamespace(root=a.root,model='v41flash',session=SESSION,port=31400,reduction='native',pinned=True,flash_deterministic=True)
            stream=private/'v41flash-dual-input-01/prover_book-2048-1024-1.jsonl'
            try:one_arm(args,folder,folder/'fixed-runtime','aero',config,stream,end,extra_flags=FLAGS)
            finally:
                if (folder/'aero/server.log').is_file():
                    fixed_ok=fixed_gate(a.root,folder,original);actual_ok=gate(a.root,False)
                    meta=run.read(folder/'gate.json');meta.update(passed=bool(fixed_ok and actual_ok));run.write(folder/'gate.json',meta)
            if not run.read(folder/'gate.json')['passed']:raise RuntimeError('Flash layout count fixed gate failed')
        else:
            passed=False
            try:formal(a.root,folder,end,verify_startup=lambda path:active_sampling(path,'13'),extra_flags=FLAGS)
            finally:
                path=folder/'prover-aero'
                if (path/'server.log').is_file():
                    count_gate(path)
                    if (path/'summary.json').is_file():passed=gate(a.root,True)
            if not passed:raise RuntimeError('Flash layout count strict formal gate failed')
