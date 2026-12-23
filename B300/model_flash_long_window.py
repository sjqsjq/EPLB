"""Flash13 native 32-step policy with only the regular cadence changed to 100 forwards."""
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
import run
from model_fixed_cohort import one_arm
from model_formal_arm_report import evidence, report as formal_report, write_csv
from model_native_budget_flash import fixed_gate, formal, report_fixed
from model_native_sampling_flash import sampling_rows
from model_commit_progress import commit_bounds
import patch_active_layer_history as history
from v3_dual_canonical import probes

SESSION='19'


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v41flash-fixed-cohort-07',private/'v41flash-fixed-cohort-13',private/f'v41flash-fixed-cohort-{SESSION}'


def prepare(root):
    _,original,prior,folder=paths(root)
    if not run.read(prior/'gate.json')['passed'] or not (prior/'prover-aero/done.json').is_file():
        raise ValueError('Flash13 fixed and actual formal evidence missing')
    previous=run.read(original/'cohorts.json')
    # A 40-forward diagnostic cannot reach a regular 100-forward window. Reuse the
    # first 112 already verified native global cohorts from the original 07 diagnostic.
    cohorts=previous['cohorts'][:112]
    config=dict(cohorts=cohorts,traced=[c for c in previous['traced'] if c in cohorts])
    if len(cohorts)!=112:
        raise ValueError('Insufficient existing fixed references for the long window')
    folder.mkdir(exist_ok=False);run.write(folder/'cohorts.json',config)
    hashes={}
    for runtime in ('fixed-runtime','formal-runtime'):
        target=folder/runtime
        shutil.copytree(prior/runtime,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
        package=target/'sglang/srt/managers/pb_oeplb'
        path=package/'modern.py';source=path.read_text();anchor='regular_window=32, recovery_window=16)'
        if source.count(anchor)!=1:
            raise ValueError('Unexpected Flash13 regular cadence anchor')
        source=source.replace(anchor,'regular_window=100, recovery_window=16)');compile(source,str(path),'exec');path.write_text(source)
        controller=package/'controller.py';source=controller.read_text()
        anchor='        self.window_count += 1\n        raw, padded = self._load_snapshot()'
        if source.count(anchor)!=1:
            raise ValueError('Unexpected snapshot source')
        source=source.replace(anchor,'        self.window_count += 1\n        snapshot_start = time.perf_counter()\n        raw, padded = self._load_snapshot()')
        anchor='        work = padded.cpu().numpy()\n'
        if source.count(anchor)!=1:
            raise ValueError('Unexpected CPU snapshot materialization boundary')
        source=source.replace(anchor,anchor+'        logger.info("[AERO-LOCAL073-WINDOW-WAIT] window=%d host_snapshot_ms=%.6f",\n'
                               '                    self.window_count, 1000 * (time.perf_counter() - snapshot_start))\n')
        compile(source,str(controller),'exec');controller.write_text(source);history.patch(controller)
        hashes[runtime]={k:run.sha(package/k) for k in ('modern.py','controller.py')}
    manifest=run.read(prior/'manifest.json')
    manifest.update(regular_window=100,recovery_window=16,previous_bounded_reference=prior.name,
                    fixed_reference=original.name,fixed_cohort_count=112,regular_window_policy_sha256=hashes,
                    native_combine=True,active_layer_history=True)
    run.write(folder/'manifest.json',manifest)


def startup(path):
    rows=sampling_rows(path)
    return len(rows)==8 and {r['rank'] for r in rows}==set(range(8)) and all(
        (r['initial'],r['track'],r['regular'],r['recovery'])==(2,2,100,16) for r in rows)


def wait_evidence(path):
    rows=[]
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        event=re.search(r'\[AERO-LOCAL073-WINDOW-WAIT\] window=(\d+) host_snapshot_ms=([\d.]+)',line)
        if rank and event:
            rows.append(dict(window=int(event[1]),rank=int(rank[1]),host_snapshot_materialization_ms=float(event[2])))
    if rows:
        write_csv(path/'window-wait.csv',rows)
        windows={r['window'] for r in rows}
        aggregates=[]
        for window in sorted(windows):
            group=[r for r in rows if r['window']==window]
            aggregates.append(dict(window=window,ranks=len(group),max_rank_host_snapshot_ms=max(r['host_snapshot_materialization_ms'] for r in group),
                                   all_rank_complete={r['rank'] for r in group}==set(range(8)) and len(group)==8))
        write_csv(path/'window-wait-max-rank.csv',aggregates)
    return bool(rows and all(r['all_rank_complete'] for r in aggregates))


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').open()]


def capacity(path,method):
    ranks,_=evidence(path,method)
    keys=('dsv4_max_num_reqs','dsv4_full_logical_tokens','dsv4_swa_tokens','dsv4_c4_tokens','dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state')
    if len(ranks)!=8 or not all(r['dsv4_pool_events'] for r in ranks):return None
    return {r['rank']:tuple(r[k] for k in keys) for r in ranks}


def gate(root,formal_arm):
    _,_,prior,folder=paths(root);path=folder/('prover-aero' if formal_arm else 'aero')
    verified,maps=history.audit(path,set(range(40)))
    waits=wait_evidence(path)
    passed=bool(verified and waits and startup(path))
    result=dict(passed=passed,actual_all_rank_startup=startup(path),actual_verified_map_publications=len(maps),
                actual_window_wait_all_ranks=waits)
    if formal_arm:
        summary=run.read(path/'summary.json');audit=engine.audit(path/'server.log','aero');_,rank_ok=evidence(path,'aero')
        commits=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
        timed=[c for c in commits if c[3]>=0 and c[4]<=summary['duration_s']]
        actual=capacity(path,'aero');base=capacity(prior/'prover-aero','aero')
        native=capacity(folder/'prover-identity','identity')
        refs=[folder/'prover-identity',folder/'prover-repeat']
        observations=records(path)
        exact=len(observations)==4096 and all(client.agreement(observations,records(p))==1 and probes(path)==probes(p) and probes(path) is not None for p in refs)
        passed=bool(passed and rank_ok and timed and not audit['staging_skips'] and exact and actual is not None and actual==base==native)
        result.update(passed=passed,exact_to_both_native=exact,actual_same_13_pool=actual is not None and actual==base,
                      actual_same_identity_pool=actual is not None and actual==native,definitely_timed_commits=len(timed),
                      definitely_timed_pairs=sum(c[1] for c in timed),all_rank_transaction_proof=rank_ok)
    run.write(path/'long_window_gate.json',result)
    return passed


def report(root,formal_arm,out):
    _,_,_,folder=paths(root);path=folder/('prover-aero' if formal_arm else 'aero')
    if formal_arm:
        formal_report(root,'v41flash',SESSION,'prover','aero',out)
        if (folder/'formal-policy-windows.csv').is_file():
            shutil.copyfile(folder/'formal-policy-windows.csv',out/'policy-windows.csv')
        if not (path/'long_window_gate.json').is_file() or not run.read(path/'long_window_gate.json')['passed']:
            with (out/'summary.csv').open() as fp:rows=list(csv.DictReader(fp))
            for row in rows:row.update(scope='diagnostic',validated_requests_per_s='')
            write_csv(out/'summary.csv',rows)
    else:
        report_fixed(folder,out,scope='first 112 prior verified pinned cohorts, sufficient to reach the 100-forward regular window')
    for name in ('long_window_gate.json','window-wait.csv','window-wait-max-rank.csv','active-layer-history.csv'):
        if (path/name).is_file():shutil.copyfile(path/name,out/name)
    if (path/'server.log').is_file():write_csv(out/'sampling-startup.csv',sampling_rows(path))
    with (out/'provenance.md').open('a') as fp:
        fp.write('Native Flash13 runtime with only the regular cadence changed from 32 to 100; recovery remains 16, '
                 'TRACK sampling interval two, 32 planner steps and eight candidate layers per window. Fixed diagnostic uses '
                 '112 previously matched global cohorts across both domains so an actual regular window and subsequent outputs '
                 'are possible. Formal timing uses the original Prover stream. Per-window host snapshot elapsed time includes '
                 'actual flush/collective wait and CPU materialization; no additional GPU synchronization was introduced. '
                 'Published mapping snapshots are independently audited. A real timed commit is mandatory for formal validity.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','fixed','formal','report-fixed','report'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--until');a=p.parse_args();os.umask(0o077)
    private,original,_,folder=paths(a.root)
    if a.action=='prepare':prepare(a.root)
    elif a.action.startswith('report'):report(a.root,a.action=='report',a.out)
    else:
        def interrupted(*_):raise TimeoutError('Long-window arm interrupted')
        signal.signal(signal.SIGTERM,interrupted);end=run.deadline(a.until)
        if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
        if a.action=='fixed':
            config=run.read(folder/'cohorts.json')
            args=SimpleNamespace(root=a.root,model='v41flash',session=SESSION,port=31400,reduction='native',pinned=True,flash_deterministic=True)
            stream=private/'v41flash-dual-input-01/prover_book-2048-1024-1.jsonl'
            try:one_arm(args,folder,folder/'fixed-runtime','aero',config,stream,end)
            finally:
                if (folder/'aero/server.log').is_file():
                    fixed_ok=fixed_gate(a.root,folder,original)
                    runtime_ok=gate(a.root,False)
                    passed=bool(fixed_ok and runtime_ok)
                    meta=run.read(folder/'gate.json');meta.update(passed=passed);run.write(folder/'gate.json',meta)
            if not run.read(folder/'gate.json')['passed']:raise RuntimeError('Long window fixed gate failed')
        else:
            passed=False
            try:
                formal(a.root,folder,end,verify_startup=startup)
            finally:
                path=folder/'prover-aero'
                if (path/'server.log').is_file():
                    wait_evidence(path)
                    if (path/'summary.json').is_file():passed=gate(a.root,True)
            if not passed:raise RuntimeError('Long window strict formal gate failed')
