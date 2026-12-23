"""Independent V3 Prover native formal controls following its actual domain fixed gate."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import client
import engine
import run
from model_commit_progress import actual_requests, commit_bounds
from model_formal_arm_report import evidence, write_csv
from model_native_budget_flash import BUDGET, LAYERS, patch_runtime, cap_evidence
from model_native_domain_gate import report as fixed_domain_report
from v3_dual_canonical import probes

SESSION = '06'
MODEL = 'v3'
DOMAIN = 'prover'
ARMS = ('repeat', 'blocked', 'aero')


def paths(root):
    private = (root / 'private').resolve()
    return private, private / 'v3-fixed-cohort-03', private / f'v3-fixed-cohort-{SESSION}'


def prepare(root):
    _, prior, folder = paths(root)
    if folder.exists():
        raise FileExistsError('Preserve prior native domain session')
    folder.mkdir()
    domain_file = folder / 'fixed-domain-gates.csv'
    fixed_domain_report(root, MODEL, domain_file)
    with domain_file.open() as stream:
        row = next(r for r in csv.DictReader(stream) if r['domain'] == DOMAIN)
    if row['domain_fixed_gate'] != 'True' or row['actual_domain_commits'] == '0':
        raise ValueError('No validated actual native Prover fixed subset')
    previous = run.read(prior / 'manifest.json')
    native = run.read(prior / 'prover-identity/launch.json')
    aero = run.read(prior / 'prover-aero/launch.json')
    source = Path(native['flags']['PYTHONPATH'])
    if source != Path(aero['flags']['PYTHONPATH']):
        raise ValueError('Original native and AERO runtime differs')
    hashes = patch_runtime(source, folder / 'runtime', legacy=True)
    (folder / 'prover-identity').symlink_to(prior / 'prover-identity', target_is_directory=True)
    run.write(folder / 'manifest.json', dict(model=MODEL, model_revision=previous['model_revision'],
              index_sha256=previous['index_sha256'], runtime_version=previous['runtime_version'],
              source_reference='v3-fixed-formal-03-prover-identity',
              source_fixed_domain_gate='v3-fixed-cohort-05/domain-gates.csv',
              budget=BUDGET, layer_cap=LAYERS, policy_sha256=hashes,
              original_native_launch_sha256=run.sha(prior / 'prover-identity/launch.json'),
              original_aero_launch_sha256=run.sha(prior / 'prover-aero/launch.json')))


def effective(path, blocked=False):
    threshold = BUDGET + 1 if blocked else 8
    ranks = set()
    for line in (path / 'server.log').open(errors='replace'):
        rank = engine._RANK.search(line)
        if rank and re.search(rf'\[AERO\] TRACK: .*budget={BUDGET} min_swaps={threshold}\b', line):
            ranks.add(int(rank[1]))
    return ranks == set(range(8))


def execute(root, arm, end, max_total_tokens=None):
    private, prior, folder = paths(root)
    if end - time.time() < 8100:
        raise RuntimeError('Startup reserve reached')
    if arm != 'repeat':
        prior_rows, _ = assess(root)
        if not any(row['arm'] == 'repeat' and row['strict_pass'] for row in prior_rows):
            raise RuntimeError('Native same-stack formal repeat failed')
    source = prior / ('prover-identity' if arm == 'repeat' else 'prover-aero')
    launch = run.read(source / 'launch.json')
    cmd, flags = launch['argv'], launch['flags']
    if max_total_tokens is not None:
        if '--max-total-tokens' in cmd:
            cmd[cmd.index('--max-total-tokens') + 1] = str(max_total_tokens)
        else:
            cmd.extend(('--max-total-tokens', str(max_total_tokens)))
    flags['PYTHONPATH'] = str(folder / 'runtime')
    for name in ('AERO_CANONICAL_MOE_SUM', 'AERO_VIRTUAL_RANK_SUM', 'AERO_NATIVE_RANK_REDUCE',
                 'AERO_VERIFY_NATIVE_RANK', 'AERO_VERIFY_MIGRATION_BYTES'):
        flags[name] = '0'
    if arm != 'repeat':
        cmd[cmd.index('--pb-oeplb-max-total-ops') + 1] = str(BUDGET)
        if arm == 'blocked':
            cmd[cmd.index('--pb-oeplb-min-swap-ops') + 1] = str(BUDGET + 1)
    stream = private / 'v3-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256'] != launch['workload_sha256']:
        raise ValueError('Frozen formal stream differs')
    dest = folder / f'prover-{arm}'
    dest.mkdir()
    run.write(dest / 'launch.json', launch)
    run.event(folder, 'starting', trial=f'prover-{arm}')
    port = int(cmd[cmd.index('--port') + 1])
    url = f'http://127.0.0.1:{port}'
    with (dest / 'server.log').open('wb') as log:
        proc = subprocess.Popen(cmd, env=dict(os.environ, **flags), stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            run.ready(proc, url, (root / 'models/v3').resolve(), dest / 'server.log',
                      min(end - 2700, time.time() + 480))
            if arm != 'repeat' and not effective(dest, blocked=arm == 'blocked'):
                raise RuntimeError('Missing all-rank effective native policy')
            run.event(folder, 'measuring', trial=f'prover-{arm}')
            with (dest / 'client.log').open('w') as fp:
                subprocess.run([sys.executable, str(run.HERE / 'client.py'), '--url', url,
                                '--requests', str(stream), '--concurrency', '128', '--probes', '4',
                                '--reference', str(folder / 'prover-identity'), '--out', str(dest)],
                               stdout=fp, stderr=subprocess.STDOUT, check=True,
                               timeout=min(600, end - 2700 - time.time()))
        finally:
            run.stop(proc)
            run.write(dest / 'audit.json', engine.audit(dest / 'server.log', 'identity' if arm == 'repeat' else 'aero'))
    run.write(dest / 'done.json', dict(completed=True))
    run.event(folder, 'done', trial=f'prover-{arm}')
    rows, _ = assess(root)
    if not next(row for row in rows if row['arm'] == arm)['strict_pass']:
        raise RuntimeError('Native domain formal output or runtime evidence failed')


def assess(root, only_arm=None):
    _, _, folder = paths(root)
    base = folder / 'prover-identity'
    base_summary, base_records, _, _, _ = actual_requests(base)
    refs = probes(base)
    rows, rank_rows = [], []
    for arm in ('identity', *ARMS):
        if only_arm is not None and arm not in ('identity', only_arm):
            continue
        dest = folder / f'prover-{arm}'
        if not (dest / 'server.log').exists():
            continue
        observed = actual_requests(dest)
        summary = run.read(dest / 'summary.json') if (dest / 'summary.json').exists() else {}
        audit = engine.audit(dest / 'server.log', 'aero' if arm in ('aero', 'blocked') else 'identity')
        ranks, rank_valid = evidence(dest, 'aero' if arm == 'aero' else 'identity')
        rank_rows.extend(dict(arm=arm, **r) for r in ranks)
        exact, rate, p90, timed = None, None, None, []
        if observed is not None:
            summary, records, _, start, _ = observed
            if summary['workload_sha256'] != base_summary['workload_sha256']:
                raise ValueError('Unpaired native formal input')
            exact = round(4096 * client.agreement(records, base_records))
            rate = len(records) / summary['duration_s']
            p90 = sorted(r['ttft_ms'] for r in records)[math.ceil(.9 * len(records)) - 1]
            if arm == 'aero':
                timed = [e for e in commit_bounds(dest / 'server.log', start)
                         if e[3] is not None and e[3] >= 0 and e[4] <= summary['duration_s']]
        serial = refs is not None and probes(dest) == refs
        base_gate = bool((dest / 'done.json').exists() and summary.get('valid') and exact == 4096
                         and serial and rank_valid and len(ranks) == 8)
        if arm in ('aero', 'blocked'):
            config = effective(dest, blocked=arm == 'blocked')
            caps = cap_evidence(dest)
            policy = config and bool(caps) and all(r['within_cap'] for r in caps)
            actual = audit['active'] and audit['sampled_forwards'] and audit['searches'] and not audit['staging_skips']
            if arm == 'aero':
                valid = bool(base_gate and policy and actual and timed and audit['issued_pairs'] == audit['committed_pairs'])
            else:
                valid = bool(base_gate and policy and actual and not audit['issued_pairs'] and not audit['commits'])
        else:
            policy = rank_valid
            valid = base_gate
        rows.append(dict(arm=arm, completed=summary.get('completed'), errors=summary.get('errors'),
                         exact_native=exact, serial_native_exact=serial, strict_pass=valid,
                         actual_policy_verified=policy, observed_req_s=rate,
                         mean_ttft_ms=summary.get('mean_ttft_ms'), p90_ttft_ms=p90,
                         route_samples=audit['sampled_forwards'], searches=audit['searches'],
                         candidate_checks=audit['candidate_checks'], planned_pairs=audit['planned_pairs'],
                         actual_commits=audit['commits'], actual_pairs=audit['committed_pairs'],
                         definitely_timed_commits=len(timed), definitely_timed_pairs=sum(e[1] for e in timed),
                         staging_skips=audit['staging_skips']))
    return rows, rank_rows


def report(root, out, only_arm=None):
    rows, ranks = assess(root, only_arm)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'summary.csv', rows)
    write_csv(out / 'rank-evidence.csv', ranks)
    _, _, folder = paths(root)
    for arm in ('blocked', 'aero'):
        if only_arm is not None and only_arm != arm:
            continue
        dest = folder / f'prover-{arm}'
        if dest.exists():
            write_csv(out / f'{arm}-policy-windows.csv', cap_evidence(dest))
    (out / 'provenance.md').write_text(
        'V3 Prover-only native reduction continuation from the real passing Prover subset '
        'of the otherwise failed full fixed-cohort-05 pilot. The previous native Identity '
        'is reused from its actual frozen 4096 stream and source runtime. A fresh native '
        'Repeat uses the same base with the bounded policy overlay inactive. Active blocked '
        'and AERO retain native reduction on that base, use 32-step/8-layer caps, and blocked '
        'sets min 33. Strict output and serial gates and true all-rank runtime evidence apply; '
        'failed observations remain visible. Capacity differences are recorded per rank. '
        'No Book or dual-domain online validity is inferred.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'report'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--until')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'prepare':
        prepare(args.root)
    elif args.action == 'report':
        report(args.root, args.out, args.arm)
    else:
        def interrupted(*_):
            raise TimeoutError('Native domain formal interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        execute(args.root, args.arm, run.deadline(args.until))
