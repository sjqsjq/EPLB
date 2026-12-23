"""Isolated native DeepEP V3 late-layer Prover continuation of the exact 07 domain subset."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import signal
import time

import client
import engine
import model_native_domain_formal as native
from model_native_domain_gate import report as domain_report
from model_native_budget_flash import cap_evidence
from model_commit_progress import commit_bounds
from model_formal_arm_report import evidence, write_csv
import patch_active_layer_history as history
import run

SESSION='11'
FLOOR=46
CAPACITY=1767168


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v3-fixed-cohort-06',private/'v3-fixed-cohort-07',private/f'v3-fixed-cohort-{SESSION}'


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').open()]


def verify(root,out):
    _,prior,fixed,_=paths(root)
    out.mkdir(parents=True,exist_ok=False)
    domain_report(root,'v3',out/'domain-gates.csv',late=True)
    with (out/'domain-gates.csv').open() as fp:
        rows=list(csv.DictReader(fp))
    prover=next(r for r in rows if r['domain']=='prover')
    book=next(r for r in rows if r['domain']=='book')
    if prover['domain_fixed_gate']!='True' or prover['actual_outputs']!='336' or prover['full_fixed_gate']!='False' or book['domain_fixed_gate']!='False':
        raise ValueError('Unexpected preserved domain-specific fixed output gate')
    source=prior/'runtime/sglang/srt';diagnostic=fixed/'fixed-runtime/sglang/srt'
    files=('layers/moe/token_dispatcher/deepep.py','layers/moe/topk.py','layers/moe/fused_moe_triton/layer.py',
           'models/deepseek_v2.py','model_executor/model_runner.py','managers/pb_oeplb/async_swapper.py',
           'managers/pb_oeplb/paper_planner.py','managers/pb_oeplb/paper_scheduler.py','managers/pb_oeplb/controller.py')
    digests=[dict(file=f,formal06_sha256=run.sha(source/f),fixed07_sha256=run.sha(diagnostic/f),
                  identical=run.sha(source/f)==run.sha(diagnostic/f)) for f in files]
    write_csv(out/'source-digests.csv',digests)
    flags=('AERO_CANONICAL_MOE_SUM','AERO_VIRTUAL_RANK_SUM','AERO_NATIVE_RANK_REDUCE','AERO_VERIFY_NATIVE_RANK')
    for path in (fixed/'aero',prior/'prover-aero',prior/'prover-identity',prior/'prover-repeat',prior/'prover-blocked'):
        launch=run.read(path/'launch.json')
        if any(launch['flags'].get(k)!='0' for k in flags):
            raise ValueError('Source is not the native DeepEP code path')
    base,rep,blocked,old=[records(prior/f'prover-{arm}') for arm in ('identity','repeat','blocked','aero')]
    if len(base)!=4096 or client.agreement(base,rep)!=1 or client.agreement(base,blocked)!=1:
        raise ValueError('Prior native controls fail exact ordered output comparison')
    summary=run.read(prior/'prover-aero/summary.json')
    commits=commit_bounds(prior/'prover-aero/server.log',summary['start_unix_ns']/1e9)
    timed=[c for c in commits if c[3]>=0 and c[4]<=summary['duration_s']]
    positions=[]
    for index,(a,b) in enumerate(zip(base,old)):
        if a['input_sha256']!=b['input_sha256']:
            raise ValueError('Unpaired original workload')
        if a['output_sha256']!=b['output_sha256']:
            positions.append(dict(index=index,start_s=b['start_s'],completion_s=b['end_s'],
                first_actual_commit_lower_s=commits[0][3],first_actual_commit_upper_s=commits[0][4],
                first_timed_commit_lower_s=timed[0][3],completed_before_first_actual_commit=b['end_s']<commits[0][3],
                completed_before_first_timed_commit=b['end_s']<timed[0][3]))
    write_csv(out/'prior06-mismatch-positions.csv',positions)
    run.write(out/'proof.json',dict(passed=True,prover_fixed_gate=True,book_fixed_gate=False,whole_fixed_gate=False,
         actual_prover_fixed_outputs=336,actual_prover_fixed_commits=3,actual_prover_fixed_pairs=96,
         prior06_first_commit_lower_s=commits[0][3],prior06_first_commit_upper_s=commits[0][4],
         prior06_mismatches=len(positions),prior06_mismatches_before_first_actual=sum(r['completed_before_first_actual_commit'] for r in positions),
         prior06_mismatches_before_first_timed=sum(r['completed_before_first_timed_commit'] for r in positions),
         prior06_initial_placement_config='trivial',prior06_actual_initial_map_snapshot_available=False))
    (out/'provenance.md').write_text('Actual 07 fixed diagnostic is split by frozen Prover and Book cohorts. The '
      'whole group and Book failed; Prover alone passed all three output/global membership references and '
      'three actual all-rank commits with byte and map audits. The fixed and formal runtimes differ in '
      'fixed route tracing hooks and original-rank reconstruction code guarded off in all native arms. '
      'The new formal runtime inherits the exact 06 native serving source, with a single late-layer eligibility '
      'restriction. Prior 06 initial layout was configured trivial, but actual initial snapshot is unavailable; '
      'its first commit interval straddles measurement start and is not definitely timed. No historical pre-first-commit outputs are inferred.\n')


def prepare(root,proof):
    _,prior,fixed,folder=paths(root)
    if not run.read(proof)['passed']:
        raise ValueError('Prover-only fixed domain proof missing')
    folder.mkdir(exist_ok=False)
    shutil.copytree(prior/'runtime',folder/'runtime',symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    controller=folder/'runtime/sglang/srt/managers/pb_oeplb/controller.py'
    source=controller.read_text()
    old='            eligible = [i for i, allowed in enumerate(stats.eligible) if allowed]'
    if source.count(old)!=1:
        raise ValueError('Prior native bounded candidate anchor differs')
    source=source.replace(old,old[:-1]+f' and i >= {FLOOR}]')
    anchor='            self._rank = model_runner.moe_ep_rank\n'
    if source.count(anchor)!=1:
        raise ValueError('Unexpected initial placement logging anchor')
    source=source.replace(anchor,anchor+'''            initial = self._meta.physical_to_logical_map_cpu
            expected = torch.arange(initial.shape[1], dtype=initial.dtype).expand_as(initial)
            initial_identity = torch.equal(initial, expected)
            logger.info("[AERO-LOCAL073-INITIAL] identity=%s shape=%dx%d sha=%s", initial_identity,
                        *initial.shape, hashlib.sha256(initial.contiguous().numpy()).hexdigest())
            if not initial_identity:
                raise RuntimeError("Native late-layer formal initial layout is not trivial")
''')
    compile(source,str(controller),'exec');controller.write_text(source);history.patch(controller)
    for arm in ('identity','repeat','blocked'):
        (folder/f'prover-{arm}').symlink_to(prior/f'prover-{arm}',target_is_directory=True)
    manifest=run.read(prior/'manifest.json')
    manifest.update(source_fixed_domain_gate='v3-fixed-cohort-07/domain-gates.csv',
                    independent_domain_proof_sha256=run.sha(proof),physical_layer_floor=FLOOR,
                    source_native_runtime='v3-fixed-cohort-06/runtime',formal_controller_sha256=run.sha(controller),
                    matched_prior_aero_and_blocked_capacity=CAPACITY,whole_fixed_gate=False,prover_fixed_gate=True)
    run.write(folder/'manifest.json',manifest)


def assess(root):
    _,prior,_,folder=paths(root);path=folder/'prover-aero'
    rows,ranks=native.assess(root,'aero')
    row=next((r for r in rows if r['arm']=='aero'),{})
    initial={}
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        match=re.search(r'\[AERO-LOCAL073-INITIAL\] identity=True shape=61x256 sha=([a-f0-9]{64})',line)
        if rank and match:
            initial[int(rank[1])]=match[1]
    initial_ok=set(initial)==set(range(8)) and len(set(initial.values()))==1
    windows=cap_evidence(path,layer_floor=FLOOR)
    verified,maps=history.audit(path,set(range(FLOOR,61)))
    actual_ranks,_=evidence(path,'aero')
    capacity=len(actual_ranks)==8 and all(r['kv_tokens']==CAPACITY for r in actual_ranks)
    exact_repeat=False
    if row.get('completed')==4096 and row.get('errors')==0:
        obs=records(path);ref=records(folder/'prover-repeat')
        exact_repeat=client.agreement(obs,ref)==1
    passed=bool(row.get('strict_pass') and initial_ok and verified and windows and all(r['within_cap'] for r in windows)
                and capacity and exact_repeat)
    result=dict(passed=passed,actual_initial_identity_all_ranks=initial_ok,actual_published_maps_verified=verified,
                actual_map_commits=len(maps),actual_all_window_caps_verified=bool(windows and all(r['within_cap'] for r in windows)),
                actual_capacity_matches_06_aero_and_blocked=capacity,actual_exact_to_native_repeat=exact_repeat,
                formal_native_identity_capacity_matches=CAPACITY==1767296,scope='prover_only',whole_07_fixed_gate=False)
    run.write(path/'late-domain-gate.json',result)
    return passed


def report(root,out):
    _,_,_,folder=paths(root);path=folder/'prover-aero'
    native.report(root,out)
    write_csv(out/'aero-policy-windows.csv',cap_evidence(path,layer_floor=FLOOR))
    initial=[]
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        match=re.search(r'\[AERO-LOCAL073-INITIAL\] identity=(True|False) shape=(\d+)x(\d+) sha=([a-f0-9]{64})',line)
        if rank and match:
            initial.append(dict(rank=int(rank[1]),identity=match[1],model_layers=int(match[2]),physical_experts=int(match[3]),map_sha256=match[4]))
    write_csv(out/'initial-map-evidence.csv',initial)
    if (path/'summary.json').is_file():
        summary=run.read(path/'summary.json')
        if summary.get('completed')==4096 and not summary.get('errors'):
            actual=records(path);ref=records(folder/'prover-identity');repeat=records(folder/'prover-repeat')
            commits=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
            timed=[c for c in commits if c[3]>=0 and c[4]<=summary['duration_s']]
            differences=[]
            for i,(a,b,c) in enumerate(zip(actual,ref,repeat)):
                if a['output_sha256']!=b['output_sha256']:
                    differences.append(dict(index=i,start_s=a['start_s'],completion_s=a['end_s'],exact_to_repeat=a['output_sha256']==c['output_sha256'],
                        first_actual_commit_lower_s=commits[0][3] if commits else None,
                        first_actual_commit_upper_s=commits[0][4] if commits else None,
                        before_first_actual=bool(commits and a['end_s']<commits[0][3]),
                        before_first_definitely_timed=bool(timed and a['end_s']<timed[0][3])))
            write_csv(out/'mismatch-positions.csv',differences)
    for name in ('active-layer-history.csv','late-domain-gate.json'):
        if (path/name).is_file():
            shutil.copyfile(path/name,out/name)
    with (out/'provenance.md').open('w') as fp:
        fp.write('This independent late-layer continuation uses the separately verified Prover-only subset of fixed07; '
                 'the whole fixed gate and Book failed. The actual timed trial uses native DeepEP, retains the 06 '
                 '32-step/8-layer and full-sampling policy, and records initial live mapping plus each published map. '
                 'Heavy weight byte audits were performed in the actual fixed07 diagnostic; formal timing uses the '
                 'same non-heavy flags as 06. Formal capacity is matched to 06 AERO and blocked; native Identity and '
                 'Repeat have a separately measured 128-slot difference.\n')
    if (path/'late-domain-gate.json').is_file() and not run.read(path/'late-domain-gate.json')['passed']:
        with (out/'summary.csv').open() as fp:
            rows=list(csv.DictReader(fp))
        for row in rows:
            if row['arm']=='aero':row['strict_pass']='False'
        write_csv(out/'summary.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('verify','prepare','run','report'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path);p.add_argument('--proof',type=Path);p.add_argument('--until')
    a=p.parse_args();os.umask(0o077);native.SESSION=SESSION
    if a.action=='verify':verify(a.root,a.out)
    elif a.action=='prepare':prepare(a.root,a.proof)
    elif a.action=='report':report(a.root,a.out)
    else:
        def interrupted(*_):raise TimeoutError('Native late-layer formal interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        try:
            native.execute(a.root,'aero',run.deadline(a.until),max_total_tokens=CAPACITY)
        finally:
            if (paths(a.root)[-1]/'prover-aero/server.log').is_file():
                passed=assess(a.root)
        if not passed:raise RuntimeError('Native late-layer formal strict gate failed')
