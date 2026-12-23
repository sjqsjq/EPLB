"""Actual isolated sparse-original-handle service correctness continuation."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import client
import engine
import modern
import run
from model_fixed_cohort import one_arm, traces
from model_formal_arm_report import evidence, report as formal_report, write_csv
from patch_sparse_native_handle import patch

CASES = {
    'v3': ('03', '08', 'v3-rank-exact-cohort-runtime-03', '03', 'book'),
    'glm53': ('03', '07', 'glm53-rank-exact-cohort-runtime-03', '04', 'prover'),
    'v41flash': ('08', '15', 'v41flash-rank-exact-cohort-runtime-08', '08', 'book'),
}


def paths(root, mid):
    old, new, fixed_runtime, formal, _ = CASES[mid]
    private = (root / 'private').resolve()
    return (private, private / f'{mid}-fixed-cohort-{old}', private / f'{mid}-fixed-cohort-{new}',
            private / fixed_runtime, private / f'{mid}-fixed-cohort-{formal}')


def reference_controls(original, config):
    tags = {('trace-' if i in config['traced'] else 'batch-') + str(i) for i in config['cohorts']}
    base = run.read(original / 'identity/outputs.json')
    expected = len(tags)*8
    gbase = traces(original / 'identity')[3]
    for arm in ('identity', 'repeat', 'blocked'):
        p = original / arm
        rec = run.read(p / 'outputs.json')
        global_members = traces(p)[3]
        if (not (p / 'done.json').exists() or len(rec) != len(base) or len(base) != expected
            or set(global_members) != tags or set(gbase) != tags
            or any((x['index'], x['input_sha256'], x['output_sha256']) !=
                   (y['index'], y['input_sha256'], y['output_sha256']) for x,y in zip(rec,base))
            or any(global_members[tag] != gbase[tag]
                   or not all(all(v is not None for v in step) for step in global_members[tag]) for tag in tags)):
            raise ValueError('Prior fixed native reference controls disagree')
        audit = run.read(p / 'audit.json')
        if audit['commits'] or audit['issued_pairs'] or (arm == 'blocked' and not audit['searches']):
            raise ValueError('Missing actual unmigrated native control evidence')
    return expected


def prepare(root, mid, proof):
    _, original, folder, fixed_source, formal = paths(root, mid)
    with proof.open() as stream:
        cases = list(csv.DictReader(stream))
    if len(cases) != 8 or any(r['timed'] != 'True' or int(r['optimized_handle_native_mismatches'])
                             or int(r['timed_output_mismatches']) for r in cases):
        raise ValueError('All eight uniform and idle-rank optimized synthetic cases must be exact')
    sparse = [r for r in cases if r['scenario'] == 'sparse']
    if len(sparse) != 4 or any(float(r['optimized_handle_vs_full_pct_gpu_ms']) >= 0 for r in sparse):
        raise ValueError('No robust sparse original-handle reduction benefit')
    if folder.exists():
        raise FileExistsError('Preserve earlier sparse service session')
    config = run.read(original / 'cohorts.json')
    expected = reference_controls(original, config)
    folder.mkdir()
    run.write(folder / 'cohorts.json', config)
    prior = run.read(formal / 'manifest.json')
    formal_source = Path(run.read(formal / f'{CASES[mid][-1]}-aero/launch.json')['flags']['PYTHONPATH'])
    hashes = {}
    for label, source in (('fixed-runtime', fixed_source), ('formal-runtime', formal_source)):
        target = folder / label
        shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
        patch(run.HERE, target / 'sglang')
        moe = target / 'sglang/srt/layers/moe'
        hashes[label] = {name:run.sha(moe / name) for name in
                         ('token_dispatcher/deepep.py','sparse_native_reduce.py','sparse_exchange.py')}
    run.write(folder / 'manifest.json', dict(model=mid, model_revision=prior['model_revision'],
              index_sha256=prior['index_sha256'], runtime_version=prior['runtime_version'],
              fixed_native_reference=original.name, formal_reference=formal.name,
              fixed_expected_outputs=expected, mode='optimized', micro_proof_sha256=run.sha(proof),
              patched_runtime_sha256=hashes))


def activation(path, mode):
    byrank = {r:set() for r in range(8)}
    for line in (path / 'server.log').open(errors='replace'):
        rank = engine._RANK.search(line)
        event = re.search(r'\[AERO-SPARSE-NATIVE\] layer=(\d+) mode=(\w+) original handle active',line)
        if rank and event and event[2] == mode:
            byrank[int(rank[1])].add(int(event[1]))
    common = set.intersection(*byrank.values())
    rows = [dict(rank=r, sparse_layers=len(v), layer_ids=' '.join(map(str,sorted(v))),
                 common_sparse_layers=len(common)) for r,v in byrank.items()]
    return bool(common) and all(v == common for v in byrank.values()), rows


def fixed_gate(root, mid):
    _, original, folder, _, _ = paths(root, mid)
    path = folder / 'aero'
    cfg = run.read(folder / 'cohorts.json')
    expected = len(cfg['cohorts'])*8
    rec = run.read(path / 'outputs.json') if (path / 'outputs.json').exists() else []
    membership = traces(path)[3]
    tags = {('trace-' if i in cfg['traced'] else 'batch-') + str(i) for i in cfg['cohorts']}
    rows = []
    for arm in ('identity','repeat','blocked'):
        reference = original / arm
        ref = run.read(reference / 'outputs.json')
        glob = traces(reference)[3]
        exact = sum((a['index'],a['input_sha256'],a['output_sha256']) ==
                    (b['index'],b['input_sha256'],b['output_sha256']) for a,b in zip(rec,ref))
        matched = sum(tag in membership and tag in glob and membership[tag] == glob[tag]
                      and all(all(v is not None for v in step) for step in membership[tag]) for tag in tags)
        rows.append(dict(reference=arm, actual_outputs=len(rec), expected_outputs=expected,
                         exact_outputs=exact, actual_matched_global_cohorts=matched, expected_cohorts=len(tags)))
    mode = run.read(folder / 'manifest.json')['mode']
    active, sparse_rows = activation(path, mode)
    audit = engine.audit(path / 'server.log','aero')
    ranks, rank_valid = evidence(path,'aero')
    byrank = {r:{'bytes':0,'map':0,'tensors':0} for r in range(8)}
    atomic = 0
    commits = []
    for line in (path / 'server.log').open(errors='replace'):
        atomic += int('[B300_COHORT_ATOMIC]' in line)
        rank = engine._RANK.search(line)
        if rank:
            value = byrank[int(rank[1])]
            value['bytes'] += 'IPC byte audit passed' in line
            value['map'] += 'published mapping audit passed' in line
            if 'IPC byte audit passed' in line and (m:=re.search(r'tensors=(\d+)',line)):
                value['tensors'] += int(m[1])
            if rank[1]=='0' and 0 < atomic <= len(cfg['cohorts']) and (m:=engine._COMMIT.search(line)):
                commits.append(dict(cohort=cfg['cohorts'][atomic-1],pairs=int(m[1]),
                                    subsequent_cohorts=len(cfg['cohorts'])-atomic))
    for row in ranks:
        row.update(byte_audits=byrank[row['rank']]['bytes'],map_audits=byrank[row['rank']]['map'],
                   byte_audited_tensors=byrank[row['rank']]['tensors'])
    passed = bool((path/'done.json').exists() and active and rank_valid and audit['active']
                  and audit['sampled_forwards'] and audit['searches'] and audit['commits'] and not audit['staging_skips']
                  and atomic == len(tags) and len(commits)==audit['commits']
                  and any(c['subsequent_cohorts'] for c in commits)
                  and all(x['actual_outputs']==x['expected_outputs']==x['exact_outputs']==expected
                          and x['actual_matched_global_cohorts']==len(tags) for x in rows)
                  and len(ranks)==8 and all(r['byte_audits']==r['map_audits']==r['committed'] for r in ranks))
    write_csv(folder/'fixed-verification.csv',rows)
    write_csv(folder/'fixed-rank-evidence.csv',ranks)
    write_csv(folder/'sparse-layers.csv',sparse_rows)
    write_csv(folder/'fixed-commit-cohorts.csv',commits)
    run.write(folder/'gate.json',dict(passed=passed,actual_sparse_all_ranks=active,actual_commits=audit['commits'],
              actual_pairs=audit['committed_pairs'],route_samples=audit['sampled_forwards'],
              planner_searches=audit['searches'],staging_skips=audit['staging_skips']))
    return passed


def fixed(root, mid, end):
    private, _, folder, _, _ = paths(root,mid)
    config=run.read(folder/'cohorts.json')
    mode=run.read(folder/'manifest.json')['mode']
    args=SimpleNamespace(root=root,model=mid,session=CASES[mid][1],port=31400,
                         reduction='native-rank',pinned=True,flash_deterministic=mid=='v41flash')
    stream=private/f'{mid}-dual-input-01/prover_book-2048-1024-1.jsonl'
    try:
        one_arm(args,folder,folder/'fixed-runtime','aero',config,stream,end,
                extra_flags={'AERO_SPARSE_NATIVE_HANDLE':mode})
    except Exception:
        if (folder/'aero/server.log').is_file():
            fixed_gate(root,mid)
        raise
    if not fixed_gate(root,mid):
        raise RuntimeError('Sparse actual fixed model correctness gate failed')


def formal(root, mid, domain, end, arm='aero'):
    private, _, folder, _, prior = paths(root,mid)
    if not run.read(folder/'gate.json')['passed']:
        raise ValueError('Missing sparse fixed model gate')
    mode=run.read(folder/'manifest.json')['mode']
    if arm=='aero':
        for control in ('identity','repeat'):
            reference=folder/f'{domain}-{control}'
            if not reference.exists():
                reference.symlink_to(prior/f'{domain}-{control}',target_is_directory=True)
            if not (reference/'done.json').exists():
                raise ValueError('Missing complete native formal control')
    template = prior/f'{domain}-{arm}'/'launch.json'
    if not template.is_file():
        if mid!='v41flash' or domain!='prover':
            raise FileNotFoundError(template)
        template=prior/f'book-{arm}'/'launch.json'
    previous=run.read(template)
    cmd,flags=previous['argv'],previous['flags']
    flags.update(PYTHONPATH=str(folder/'formal-runtime'),AERO_SPARSE_NATIVE_HANDLE=mode)
    if flags.get('AERO_VERIFY_MIGRATION_BYTES')!='0' or flags.get('AERO_VERIFY_NATIVE_RANK')!='0':
        raise ValueError('Heavy formal trace flags forbidden')
    stream=private/f'{mid}-fixed-formal-input-01/{domain}-4096-1024-1.jsonl'
    digest=client.prepare(stream)[1]['workload_sha256']
    if mid=='v41flash' and domain=='prover' and not (prior/f'{domain}-{arm}'/'launch.json').exists():
        old=private/'v41flash-fixed-cohort-07'/f'{domain}-identity'/'launch.json'
        if run.read(old)['workload_sha256']!=digest:
            raise ValueError('Frozen Flash Prover original stream differs')
        previous['workload_sha256']=digest
    if digest!=previous['workload_sha256']:
        raise ValueError('Frozen original formal stream differs')
    dest=folder/f'{domain}-{arm}';dest.mkdir()
    run.write(dest/'launch.json',previous);run.event(folder,'starting',trial=f'{domain}-{arm}')
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}"
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            model=(root/'models'/mid).resolve()
            limit=min(end-2700,time.time()+480)
            if mid=='v3':
                run.ready(proc,url,model,dest/'server.log',limit)
            else:
                modern.ready(proc,url,model,limit,dest/'server.log')
            run.event(folder,'measuring',trial=f'{domain}-{arm}')
            with (dest/'client.log').open('w') as fp:
                client_cmd=[sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                            '--concurrency','128','--probes','4','--out',str(dest)]
                if arm!='identity':
                    client_cmd+=['--reference',str(folder/f'{domain}-identity')]
                subprocess.run(client_cmd,stdout=fp,stderr=subprocess.STDOUT,
                               check=True,timeout=min(600,end-2700-time.time()))
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log','aero' if arm=='aero' else 'identity'))
    active, rows=activation(dest,mode)
    write_csv(dest/'sparse-layers.csv',rows)
    if arm=='aero' and not active:
        raise RuntimeError('No matching sparse handle activation in actual formal ranks')
    if arm!='aero' and (active or run.read(dest/'audit.json')['commits']):
        raise RuntimeError('Unexpected native control migration or sparse activation')
    run.write(dest/'done.json',dict(completed=True));run.event(folder,'done',trial=f'{domain}-{arm}')


def report_fixed(root,mid,out):
    _,_,folder,_,_=paths(root,mid)
    out.mkdir(parents=True,exist_ok=False)
    for name in ('manifest.json','cohorts.json','gate.json','fixed-verification.csv','fixed-rank-evidence.csv',
                 'fixed-commit-cohorts.csv','sparse-layers.csv'):
        if (folder/name).is_file():
            shutil.copyfile(folder/name,out/name)
    (out/'provenance.md').write_text('Actual fixed model diagnostic of sparse original-handle native rank reconstruction, '
       'same prior real references and measured eight-rank global cohort membership. Actual per-rank issue, commit, byte and '
       'map audits, and sparse-path execution on common layers are required. Any failed output or runtime gate is retained. '
       'Heavy diagnostics are excluded from conditional formal service timing.\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','fixed','formal','report-fixed','report'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--model',choices=CASES,required=True)
    parser.add_argument('--domain',choices=('prover','book'))
    parser.add_argument('--arm',choices=('aero','identity','repeat'),default='aero')
    parser.add_argument('--proof',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--until')
    a=parser.parse_args();os.umask(0o077)
    if a.action=='prepare':
        prepare(a.root,a.model,a.proof)
    elif a.action=='report-fixed':
        report_fixed(a.root,a.model,a.out)
    elif a.action=='report':
        formal_report(a.root,a.model,CASES[a.model][1],a.domain,a.arm,a.out)
        p=paths(a.root,a.model)[2]/f'{a.domain}-{a.arm}'/'sparse-layers.csv'
        if p.is_file():shutil.copyfile(p,a.out/p.name)
    else:
        def interrupted(*_):raise TimeoutError('Sparse model arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        end=run.deadline(a.until)
        if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
        if a.action=='fixed':fixed(a.root,a.model,end)
        else:formal(a.root,a.model,a.domain,end,a.arm)


if __name__=='__main__':
    main()
