"""One short 1024/32 arm, under the campaign supervisor's existing two locks.

--private is the read-only 083/084 archive. --work may be a different
private volume. Never deploy or patch an engine from this driver.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys

import client
import export
import models
import run
from qwen_extra_report import audit_ranks
from qwen_local083_modes import save, setup
from qwen_local087_window_audit import read_arm, kv_tokens

FIXED = ('fixed32', 'fixed64')
METRICS = ('padded', 'raw')
KV = 990336
RUNTIME_KEYS = ('runtime_code_sha', 'strict_source_sha256', 'config')


def name(domain, mode):
    return f'q235-local090-{domain}-{mode}-32'


def job_for(domain, mode):
    count = 8192 if domain == 'prover_book' else 4096
    return run.Trial('main', 8, count, 1024, 32, 128, 1, domain, mode if mode in FIXED else 'aero')


def runtime(a):
    """Pin the original deployment or a *previously* preflighted metric variant."""
    if a.metric_preflight and a.mode not in METRICS:
        raise ValueError('Fixed controls must use the original 084 runtime')
    if not a.metric_preflight:
        strict, pkg, base, model = setup(a.private)
    else:
        strict = run.read(a.metric_preflight)
        pkg = Path(strict['active_sglang'])
        base = run.read(a.private/'q235-prover-book-256-padded/manifest.json')
        model = Path(base['config']['model'])
        if not strict['strict'] or strict['status'] != 'passed' or models.check_model(model, 'q235') != strict['model']:
            raise ValueError('Missing verified metric deployment')
        if not strict['source_sha256'] or any(run.sha(pkg/k) != v for k,v in strict['source_sha256'].items()):
            raise ValueError('Metric deployment changed since preflight')
    if a.mode in METRICS:
        manager = 'srt/managers/pb_oeplb/'
        for file, marker in [('config.py', 'AERO_RAW_PLANNER'), ('controller.py', '[AERO-PLANNER-CONTROL]')]:
            key = manager + file
            if key not in strict['source_sha256'] or marker not in (pkg/key).read_text():
                raise ValueError('No verified raw/padded switch. Skip this control.')
    return pkg, model, dict(runtime_code_sha=base['code_sha'], config=base['config'],
                            strict_source_sha256=strict['source_sha256'])


def reference(a):
    if a.mode == 'raw':
        return a.work/name(a.domain, 'padded')
    if a.mode == 'padded':
        return None
    return a.private/f'q235-local084-{a.domain}-aero-32'


def check_reference(ref, manifest, digest):
    old = run.read(ref/'manifest.json')
    if any(old[k] != manifest[k] for k in RUNTIME_KEYS):
        raise ValueError('Reference runtime differs')
    path, item, _ = read_arm(ref.parent, ref.name)
    if kv_tokens(path) != KV or item[0]['workload_sha256'] != digest:
        raise ValueError('Reference KV capacity or ordered workload differs')
    return path, item


def execute(a):
    from local090_budget import guard
    job = job_for(a.domain,a.mode)
    end = run.deadline(a.until)
    estimate = 780 if job.count == 8192 else 540
    # Admit the first metric arm only when the pair fits. A single arm
    # would provide no raw-vs-padded comparison.
    admission = 2 * estimate + 90 if a.mode == 'padded' else estimate
    guard(a.work, end, admission)
    pkg, a.model, manifest = runtime(a)
    old_inputs = 'q235-local084-controls-inputs' if job.count == 8192 else 'q235-02/inputs'
    source = a.private/old_inputs/job.stream
    if run.sha(source) != source.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen stream changed')
    _, meta = client.prepare(source)
    ref = reference(a)
    if ref:
        check_reference(ref, manifest, meta['workload_sha256'])
    root = a.work/name(a.domain, a.mode)
    root.mkdir(mode=0o700, exist_ok=False)
    (root/'inputs').mkdir()
    # Absolute read-only references work across filesystems without duplicating requests.
    for suffix in ('.jsonl','.sha256','.metadata.json'):
        src = source.with_suffix(suffix).resolve(strict=True)
        (root/'inputs'/src.name).symlink_to(src)
    os.environ.update(PYTHONPATH=str(pkg.parent), PYTHONDONTWRITEBYTECODE='1',
                      AERO_PREPARE_INDICES='1', AERO_REUSE_IPC='1', AERO_VERIFY_MIGRATION_BYTES='0',
                      AERO_IPC_CACHE_ROUND='1', AERO_FORWARD_EVENT='0', AERO_PREBUILD_IPC='0',
                      AERO_PROFILE_MIGRATION='1', AERO_FIRST_WAVE_TRACE='0', AERO_WINDOW_PHASE_TRACE='0',
                      AERO_LATE_ROUTE_PREPARE_ROWS='8', AERO_RAW_PLANNER=str(int(a.mode=='raw')),
                      B300_STAGING_MIB=str(manifest['config']['staging_mib']))
    sha = subprocess.check_output(['git','-C',str(run.ROOT),'rev-parse','HEAD'],text=True).strip()
    manifest.update(created=run.utc(), code_sha=sha, driver_sha256=run.sha(Path(__file__)),
                    end=end, mode=a.mode, workload_sha256=meta['workload_sha256'])
    run.write(root/'manifest.json',manifest)
    original = run.command
    def command(trial, model, port):
        kind, argv, env = original(trial,model,port)
        argv.extend(('--max-total-tokens',str(KV)))
        env['AERO_RAW_PLANNER'] = str(int(a.mode=='raw'))
        return kind, argv, env
    run.command = command
    try:
        guard(a.work, end, admission)
        run.event(root,'starting',trial=job.key,mode=a.mode)
        a.archive_reserve_seconds = 900
        run.run_one(a,root,job,manifest)
    except BaseException as exc:
        run.event(root,'failed',trial=job.key,error=type(exc).__name__)
        raise
    finally:
        run.command = original


def verify(path, row, mode):
    if kv_tokens(path) != KV:
        raise ValueError('Mismatched realized KV')
    audit_ranks(path/'server.log',row)
    if mode in FIXED:
        if row['method'] != mode or not row['FIXED'] or row['FIXED'] != row['windows']:
            raise ValueError('Fixed policy not active')
    else:
        if row['method']!='aero' or row['FIXED'] or not row['windows']:
            raise ValueError('Adaptive policy not active')
        lines = (path/'server.log').read_text(errors='replace').splitlines()
        for rank in range(8):
            local = [s for s in lines if f' EP{rank}]' in s]
            markers = [s for s in local if '[AERO-PLANNER-CONTROL]' in s]
            block = 1 if mode=='raw' else row['alignment']
            if (len(markers)!=1 or f'metric={mode} collection=padded threshold_block={block}' != markers[0].split('[AERO-PLANNER-CONTROL] ')[-1]
                    or not any('[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8' in s for s in local)):
                raise ValueError('Missing planner metric or cadence evidence')


def phases(path, row, mode):
    with (path/'requests.jsonl').open() as stream:
        records = [json.loads(s) for s in stream]
    if len(records)!=row['requests']:
        raise ValueError('Incomplete stream')
    chunks = {}
    for i, (r, (phase,domain)) in enumerate(zip(records, export.scenario_order(row['scenario'], len(records)))):
        if ((r['index'],r['phase'],r['domain'],r['input_tokens'],r['output_tokens']) != (i,phase,domain,1024,32)
                or not 0 <= r['start_s'] <= r['end_s'] <= row['duration_s']):
            raise ValueError('Wrong input order, timing or token count')
        chunks.setdefault(domain,[]).append(r)
    result = []
    last = 0
    for domain, values in chunks.items():
        start = min(v['start_s'] for v in values)
        stop = max(v['end_s'] for v in values)
        if start < last or stop <= start:
            raise ValueError('Missing drain or nonpositive segment')
        tpot = [v['tpot_ms'] for v in values if v['tpot_ms'] is not None]
        result.append(dict(mode=mode,domain=domain,requests=len(values),first_send_s=start,
                           last_completion_s=stop,duration_s=stop-start,requests_per_s=len(values)/(stop-start),
                           mean_ttft_ms=mean(v['ttft_ms'] for v in values),valid_tpot=len(tpot),
                           mean_tpot_ms=mean(tpot) if tpot else None))
        last = stop
    return result, sorted(r['ttft_ms'] for r in records)


def report(a):
    root = a.work/name(a.domain,a.mode)
    manifest = run.read(root/'manifest.json')
    path, item, windows = read_arm(a.work,root.name)
    row = item[0]
    job = job_for(a.domain,a.mode)
    if (manifest['mode']!=a.mode or manifest['code_sha']!=row['code_sha']
            or manifest['workload_sha256']!=row['workload_sha256']
            or (row['ep'],row['concurrency'],row['scenario'],row['requests'],row['input_len'],row['output_len'])
            != (8,128,a.domain,job.count,1024,32)):
        raise ValueError('Wrong arm, deployment or workload')
    verify(path,row,a.mode)
    parts, ttft = phases(path,row,a.mode)
    summary = dict(row,control=a.mode,kv_tokens=KV,p90_ttft_ms=ttft[math.ceil(.9*len(ttft))-1])
    pairs = []
    ref = reference(a)
    if ref:
        old_path, old = check_reference(ref,manifest,row['workload_sha256'])
        old_mode = 'padded' if a.mode=='raw' else 'aero'
        if old_mode=='padded':
            verify(old_path, old[0], old_mode)
            if run.read(ref/'manifest.json')['driver_sha256'] != manifest['driver_sha256']:
                raise ValueError('Metric control drivers differ')
        if old[0]['method']!='aero':
            raise ValueError('Expected adaptive reference')
        # Only the driver revision differs. Both revisions stay in the exported pair.
        paired = export.compare((dict(row,code_sha=old[0]['code_sha']),*item[1:]),old)
        paired.update(method=a.mode,baseline=old_mode,code_sha=row['code_sha'],reference_code_sha=old[0]['code_sha'])
        pairs.append(paired)
        parts.extend(phases(old_path,old[0],old_mode)[0])
    if a.mode=='raw':
        for w in windows:
            w['worst_raw_ratio'] = w.pop('worst_padded_ratio')
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/'summary.csv',[summary])
    save(a.out/'phases.csv',parts)
    save(a.out/'windows.csv',windows)
    save(a.out/'pairs.csv',pairs)
    (a.out/'provenance.md').write_text(
        f'EP8 C128 1024/32 {a.domain} {a.mode}, verified eight-rank KV, expert weights, swaps and policy. '
        'Pairs are new control relative to the named reference. Full duration uses the client clock. '
        'Each phase spans its first send through its final completion. Output matches use ordered sequence digests. '
        'Raw/padded controls use the same padded recorder and the planner metric with its corresponding block unit.\n')
    print(json.dumps({k:summary[k] for k in ('control','requests','requests_per_s','commits','committed_pairs','kv_tokens')}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('run','report'))
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--work',type=Path)
    p.add_argument('--domain',choices=('prover_book','book','prover'),default='prover_book')
    p.add_argument('--mode',choices=FIXED+METRICS,required=True)
    p.add_argument('--metric-preflight',type=Path)
    p.add_argument('--until',default='2026-12-24T03:08:21Z')
    p.add_argument('--port',type=int,default=31080)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    a.private=a.private.resolve(strict=True)
    a.work=(a.work or a.private).resolve(strict=True)
    os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if a.action=='run':
        if a.private == a.work:
            p.error('Use separate read-only history and writable work roots')
        if a.work==run.ROOT or run.ROOT in a.work.parents:
            p.error('Choose a private work directory outside Git')
        execute(a)
    elif a.out:
        report(a)
    else:
        p.error('report requires --out')


if __name__=='__main__':
    main()
