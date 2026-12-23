"""Matched Qwen fixed-window collection and commit timing controls."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys

import engine
import export
import models
import run

MODES = ('fixed16', 'all16', 'immediate16')
DOMAINS = ('prover', 'book')


def setup(private):
    strict = run.read(private/'q235.route-production.strict.json')
    package = Path(strict['active_sglang'])
    base = private/'q235-prover-book-256-fixed16'
    previous = run.read(base/'manifest.json')
    model = Path(previous['config']['model'])
    if not strict['strict'] or strict['status'] != 'passed':
        raise ValueError('Missing strict preflight')
    if any(run.sha(package/name) != digest for name, digest in strict['source_sha256'].items()):
        raise ValueError('Installed source differs from strict preflight')
    if models.check_model(model, 'q235') != strict['model']:
        raise ValueError('Pinned model differs')
    return strict, package, previous, model


def session(private, domain, mode):
    return private/f'q235-local083-{domain}-{mode}-01'


def execute(args):
    private = args.private
    strict, package, previous, model = setup(private)
    end = run.deadline(args.until)
    if end-run.time.time() < 8100 or shutil.disk_usage(private).free < 1024**3:
        raise RuntimeError('Startup budget or available disk insufficient')
    folder = session(private, args.domain, args.mode)
    folder.mkdir(exist_ok=False)
    args.model = model
    job = run.Trial('main', 8, 4096, 1024, 32, 128, 1, args.domain, args.mode)
    source = private/'q235-02/inputs'/job.stream
    if run.sha(source) != source.with_suffix('.sha256').read_text().strip():
        raise ValueError('Original frozen stream changed')
    (folder/'inputs').mkdir()
    for suffix in ('.jsonl', '.sha256', '.metadata.json'):
        src = source.with_suffix(suffix)
        os.link(src, folder/'inputs'/src.name)
    os.environ.update(PYTHONPATH=str(package.parent), PYTHONDONTWRITEBYTECODE='1',
                      AERO_PREPARE_INDICES='1', AERO_REUSE_IPC='1',
                      AERO_VERIFY_MIGRATION_BYTES='0', AERO_IPC_CACHE_ROUND='1',
                      AERO_FORWARD_EVENT='0', AERO_PREBUILD_IPC='0',
                      AERO_PROFILE_MIGRATION='1', AERO_FIRST_WAVE_TRACE='0',
                      AERO_WINDOW_PHASE_TRACE='0', AERO_LATE_ROUTE_PREPARE_ROWS='8')
    manifest = dict(created=run.utc(), code_sha=os.environ['LOCAL083_CODE_SHA'], end=end,
                    runtime_code_sha=previous['code_sha'], config=previous['config'],
                    strict_source_sha256=strict['source_sha256'])
    run.write(folder/'manifest.json', manifest)
    old_command = run.command

    def command(trial, model, port):
        kind, argv, env = old_command(trial, model, port)
        argv.extend(('--max-total-tokens', '990336'))
        return kind, argv, env

    run.command = command
    run.event(folder, 'starting', trial=job.key)
    try:
        run.run_one(args, folder, job, manifest)
    except BaseException as exc:
        run.event(folder, 'failed', trial=job.key, error=type(exc).__name__)
        raise
    finally:
        run.command = old_command


def save(path, rows):
    if rows:
        with path.open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def report(args):
    folder = session(args.private, args.domain, args.mode)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    status = run.read(folder/'status.json') if (folder/'status.json').exists() else {}
    paths = list((folder/'runs').glob('*/done.json'))
    if len(paths) != 1:
        (out/'provenance.md').write_text(f'LOCAL-083 {args.domain} {args.mode}: no complete done marker. Actual state {status.get("action", "preflight_failed")}; {status.get("error", "unknown")}. Private logs retained. No validated throughput.\n')
        return
    path = paths[0]
    item = export.read_run(path)
    row = item[0]
    local = path.parent
    audit = engine.audit(local/'server.log', 'aero')
    if not audit['active'] or any(row[k] != audit[k] for k in export.CHECKS):
        raise ValueError('Actual backend audit differs')
    ranks = []
    lines = (local/'server.log').read_text(errors='replace').splitlines()
    expected = None
    for rank in range(8):
        logs = [line for line in lines if f' EP{rank}]' in line]
        modes = sum(line.endswith(f'[B300] variant={args.mode}') for line in logs)
        windows = sum('[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8' in line for line in logs)
        kv = [int(m[1]) for line in logs if (m := re.search(r'KV Cache is allocated\. #tokens: (\d+)', line))]
        issues = [(int(m[1]), int(m[2])) for line in logs if (m := engine._ISSUE.search(line))]
        commits = [(int(m[1]), int(m[3])) for line in logs if (m := engine._COMMIT.search(line))]
        live = any('qwen audit passed' in line for line in logs)
        if modes != 1 or not windows or len(kv) != 1 or not live:
            raise ValueError('Missing actual rank mode, KV or live weight audit')
        if commits != [(n, sum(p[1] for p in issues[:i+1])) for i, (_, n) in enumerate(issues)]:
            raise ValueError('Incomplete rank commit sequence')
        if expected is not None and expected != issues:
            raise ValueError('Unequal cross-rank plans')
        expected = issues
        ranks.append(dict(rank=rank, kv_tokens=kv[0], mode=args.mode,
                          issued=len(issues), commits=len(commits), pairs=sum(n for _, n in issues), live_weight_audit=live))
    if len(set(r['kv_tokens'] for r in ranks)) != 1 or len(expected) != row['commits'] or sum(n for _, n in expected) != row['committed_pairs']:
        raise ValueError('Incomplete rank capacity or migration proof')
    times = sorted(json.loads(line)['ttft_ms'] for line in (local/'requests.jsonl').open())
    summary = dict(row, kv_tokens=ranks[0]['kv_tokens'], p90_ttft_ms=times[math.ceil(.9*len(times))-1],
                   actual_migration=bool(row['commits']), matched_fixed16_pool=None, matching_fixed16=None)
    reference = session(args.private, args.domain, 'fixed16')
    refpaths = list((reference/'runs').glob('*/done.json'))
    if refpaths:
        ref = export.read_run(refpaths[0])
        pair = export.compare(item, ref)
        summary['matching_fixed16'] = pair['matching_requests']
        refkv = {int(m[1]) for line in (refpaths[0].parent/'server.log').open(errors='replace')
                 if (m := re.search(r'KV Cache is allocated\. #tokens: (\d+)', line))}
        summary['matched_fixed16_pool'] = refkv == {ranks[0]['kv_tokens']}
        save(out/'pairs.csv', [pair])
    save(out/'summary.csv', [summary])
    save(out/'rank-evidence.csv', ranks)
    windows = [dict(zip(export.WINDOW_FIELDS, r)) for r in export.window_rows(local, row)]
    save(out/'windows.csv', windows)
    manifest = run.read(folder/'manifest.json')
    (out/'provenance.md').write_text(
        f'LOCAL-083 Qwen EP8 C128 independent {args.domain} 4096-request 1024/32 fixed-window {args.mode} control. '
        f'Actual installed runtime {manifest["runtime_code_sha"]}, strict preflight source hashes rechecked. '
        'All eight actual variant declarations, live routed FP8 weight and scale audits, KV allocation and ordered issue/commit counts checked. '
        'Fixed16 and Immediate16 collect Prefill; All16 also collects Decode. Immediate16 invokes finish_pending_migration immediately after issue; all use the same transport. '
        'Output agreement to the domain Fixed16 is measured and retained. Full client duration includes all requests; host migration duration is cumulative. '
        'Capacity differences and absent migration are separately visible. Private original inputs, outputs and logs retained.\n')
    print(json.dumps({k: summary[k] for k in ('requests','requests_per_s','output_tokens_per_s','sampled_forwards','commits','committed_pairs','kv_tokens','matching_fixed16')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('check', 'run', 'report'))
    p.add_argument('--private', type=Path, required=True)
    p.add_argument('--domain', choices=DOMAINS)
    p.add_argument('--mode', choices=MODES)
    p.add_argument('--until', default='2026-12-24T03:08:21Z')
    p.add_argument('--port', type=int, default=31080)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.action == 'check':
        setup(args.private)
        for domain in DOMAINS:
            source = args.private/'q235-02/inputs'/f'{domain}-4096-1024-32.jsonl'
            if run.sha(source) != source.with_suffix('.sha256').read_text().strip():
                raise ValueError('Frozen stream mismatch')
        print('Strict runtime and both frozen streams verified')
    elif args.action == 'run':
        execute(args)
    else:
        report(args)


if __name__ == '__main__':
    main()
