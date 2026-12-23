"""LOCAL-067: retain formal collection/search while prohibiting migration."""
import argparse
import json
import math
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
import modern
import run
from model_formal_arm_report import evidence, write_csv
from v3_dual_canonical import probes

CASES = {'v41flash': ('07', 'prover'), 'v3': ('03', 'book'), 'glm53': ('04', 'prover'),
         'v41flash13': ('13', 'prover')}


def model_id(mid):
    return 'v41flash' if mid == 'v41flash13' else mid


def budget(mid):
    return 32 if mid == 'v41flash13' else 300


def paths(root, mid):
    session, domain = CASES[mid]
    mid = model_id(mid)
    private = (root / 'private').resolve()
    original = private / f'{mid}-fixed-cohort-{session}'
    folder = private / f'{mid}-fixed-formal-{session}-{domain}-blocked-01'
    stream = private / f'{mid}-fixed-formal-input-01/{domain}-4096-1024-1.jsonl'
    return original, folder, stream, domain


def blocked_config(path, mid):
    ranks = set()
    pairs = budget(mid)
    for line in path.open(errors='replace'):
        rank = engine._RANK.search(line)
        if rank and re.search(rf'\[AERO\] TRACK: .*budget={pairs} min_swaps={pairs+1}\b', line):
            ranks.add(int(rank[1]))
    if mid == 'v41flash13':
        from model_native_sampling_flash import active_sampling
        if not active_sampling(path.parent, '13'):
            return False
    return ranks == set(range(8))


def execute(root, mid, end):
    original, folder, stream, domain = paths(root, mid)
    pairs = budget(mid)
    if end - time.time() < 8100:
        raise RuntimeError('Startup reserve reached')
    if not run.read(original / 'gate.json')['passed']:
        raise RuntimeError('Original migration diagnostic gate missing')
    source = original / f'{domain}-aero'
    if not (source / 'done.json').is_file():
        raise RuntimeError('Original formal AERO arm missing')
    launch = run.read(source / 'launch.json')
    cmd, flags = launch['argv'], launch['flags']
    config = client.prepare(stream)[1]
    if config['workload_sha256'] != launch['workload_sha256']:
        raise ValueError('Frozen workload differs')
    if flags.get('AERO_VERIFY_MIGRATION_BYTES') != '0' or flags.get('AERO_VERIFY_NATIVE_RANK') != '0':
        raise ValueError('Unexpected heavyweight diagnostic flag')
    folder.mkdir(mode=0o700)
    dest = folder / 'blocked'
    dest.mkdir()
    runtime = Path(flags['PYTHONPATH'])
    if mid == 'v3':
        assert cmd[cmd.index('--pb-oeplb-max-total-ops') + 1] == '300'
        cmd[cmd.index('--pb-oeplb-min-swap-ops') + 1] = '301'
    else:
        target = folder / 'runtime'
        shutil.copytree(runtime, target, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
        control = target / 'sglang/srt/managers/pb_oeplb/modern.py'
        if control.is_symlink():
            raise ValueError('Controller must be an isolated file')
        old = '    ctrl = PBOEPLBController(cfg, proxy)'
        code = control.read_text()
        if code.count(old) != 1:
            raise ValueError('Unexpected modern controller anchor')
        code = code.replace(old, f'    if cfg.max_total_ops != {pairs} or diagnostic:\n'
                            '        raise ValueError("Formal blocked control requires the original policy")\n'
                            f'    cfg.min_swap_ops = {pairs+1}\n' + old)
        compile(code, str(control), 'exec')
        control.write_text(code)
        flags['PYTHONPATH'] = str(target)
        assert flags.get('B300_COHORT_BLOCK') == '0'
    model = (root / 'models' / model_id(mid)).resolve()
    port = int(cmd[cmd.index('--port') + 1])
    url = f'http://127.0.0.1:{port}'
    run.write(folder / 'manifest.json', dict(model=mid, original=original.name, domain=domain,
              cutoff=end, model_revision=run.read(original / 'manifest.json')['model_revision'],
              original_launch_sha256=run.sha(source / 'launch.json'), min_swap_ops=pairs+1, max_total_ops=pairs,
              driver_sha256=run.sha(Path(__file__))))
    run.write(dest / 'launch.json', launch)
    run.event(folder, 'starting', trial='blocked')
    with (dest / 'server.log').open('wb') as log:
        proc = subprocess.Popen(cmd, env=dict(os.environ, **flags), stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            limit = min(end - 2700, time.time() + 480)
            if mid == 'v3':
                run.ready(proc, url, model, dest / 'server.log', limit)
            else:
                modern.ready(proc, url, model, limit, dest / 'server.log')
            if not blocked_config(dest / 'server.log', mid):
                raise RuntimeError('Missing all-rank effective blocked policy')
            run.event(folder, 'measuring', trial='blocked')
            with (dest / 'client.log').open('w') as fp:
                subprocess.run([sys.executable, str(run.HERE / 'client.py'), '--requests', str(stream),
                                '--url', url, '--concurrency', '128', '--probes', '4', '--out', str(dest),
                                '--reference', str(original / f'{domain}-identity')], stdout=fp,
                               stderr=subprocess.STDOUT, check=True, timeout=min(600, end - 2700 - time.time()))
        finally:
            run.stop(proc)
            run.write(dest / 'audit.json', engine.audit(dest / 'server.log', 'aero'))
    row = assess(root, mid)[0]
    if not row['strict_pass']:
        raise RuntimeError('Blocked control failed strict native/output/route/no-issue gate')
    run.write(dest / 'done.json', dict(completed=True))
    run.event(folder, 'done', trial='blocked')


def assess(root, mid):
    original, folder, stream, domain = paths(root, mid)
    dest = folder / 'blocked'
    rows = []
    rank_rows = []
    references = {arm: original / f'{domain}-{arm}' for arm in ('identity', 'repeat', 'aero')}
    for arm, path in list(references.items()) + [('blocked', dest)]:
        summary = run.read(path / 'summary.json') if (path / 'summary.json').exists() else {}
        audit = engine.audit(path / 'server.log', 'aero' if arm in ('aero', 'blocked') else 'identity') if (path / 'server.log').exists() else {}
        ranks, rank_valid = evidence(path, 'identity' if arm == 'blocked' else arm)
        rank_rows.extend(dict(arm=arm, **r) for r in ranks)
        exact = {}
        complete = summary.get('completed') == 4096 and summary.get('errors') == 0
        tail = ''
        if complete:
            jobs, config = client.prepare(stream)
            records = [json.loads(line) for line in (path / 'requests.jsonl').open()]
            if summary['workload_sha256'] != config['workload_sha256'] or len(records) != 4096 or any(
                    r['index'] != i or r['input_sha256'] != jobs[i][0]['input_sha256'] for i, r in enumerate(records)):
                raise ValueError('Actual request order differs from frozen stream')
            tail = sorted(r['ttft_ms'] for r in records)[math.ceil(.9 * len(records)) - 1]
            for ref, ref_path in references.items():
                other = [json.loads(line) for line in (ref_path / 'requests.jsonl').open()]
                if len(other) == 4096 and not any('error' in r for r in other):
                    exact[ref] = round(4096 * client.agreement(records, other))
        probe_match = probes(path) is not None and probes(path) == probes(references['identity'])
        effective = arm == 'blocked' and (path / 'server.log').is_file() and blocked_config(path / 'server.log', mid)
        pools_match = True
        if mid == 'v41flash13' and arm == 'blocked':
            pool_keys = ('dsv4_max_num_reqs','dsv4_full_logical_tokens','dsv4_swa_tokens',
                         'dsv4_c4_tokens','dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state')
            actual = {r['rank']: tuple(r[k] for k in pool_keys) for r in ranks}
            pools_match = all(actual == {r['rank']: tuple(r[k] for k in pool_keys)
                              for r in rank_rows if r['arm'] == ref} for ref in references)
        strict = bool(arm == 'blocked' and complete and summary.get('valid') and exact.get('identity') == 4096
                      and probe_match and rank_valid and effective and len(ranks) == 8
                      and all(r['kv_allocation_events'] or r['dsv4_pool_events'] for r in ranks)
                      and audit.get('active') and audit.get('sampled_forwards', 0) > 0 and audit.get('searches', 0) > 0
                      and pools_match and audit.get('planned_pairs', budget(mid)+1) <= budget(mid) * audit.get('windows', 0)
                      and not any(audit.get(k) for k in ('issued_plans', 'issued_pairs', 'commits', 'committed_pairs', 'staging_skips')))
        rows.append(dict(arm=arm, completed=summary.get('completed'), errors=summary.get('errors'),
                         exact_identity=exact.get('identity'), exact_repeat=exact.get('repeat'), exact_aero=exact.get('aero'),
                         serial_native_exact=probe_match, strict_pass=strict, actual_blocked_all_ranks=effective,
                         requests_per_s=summary.get('requests_per_s'), mean_ttft_ms=summary.get('mean_ttft_ms'), p90_ttft_ms=tail,
                         route_samples=audit.get('sampled_forwards'), searches=audit.get('searches'), candidate_checks=audit.get('candidate_checks'),
                         planned_pairs=audit.get('planned_pairs'), issued_pairs=audit.get('issued_pairs'),
                         commits=audit.get('commits'), committed_pairs=audit.get('committed_pairs'), staging_skips=audit.get('staging_skips')))
        if mid == 'v41flash13':
            rows[-1]['matched_dsv4_pools'] = pools_match if arm == 'blocked' else ''
    return rows[-1], rows, rank_rows


def report(root, mid, out):
    original, folder, _, domain = paths(root, mid)
    row, rows, ranks = assess(root, mid)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'summary.csv', rows)
    write_csv(out / 'rank-evidence.csv', ranks)
    (out / 'provenance.md').write_text(
        f'{"LOCAL-068" if mid == "v41flash13" else "LOCAL-067"} {mid} {domain}, '
        f'frozen original {original.name} single-domain 4096×1024/1 C128 EP8. '
        'Blocked uses the actual original AERO launch, preserving its native/reconstructed reduction path. '
        f'Only the migration threshold changes to {budget(mid)+1} over the {budget(mid)} pair budget (modern isolated copy). '
        'All eight effective startup policy records, actual nonzero sampling/search, zero issues/commits, '
        'native ordered outputs and serial probes are required. Original Identity, Repeat and AERO are retained '
        'for comparison, including non-exact outputs. Observations failing the gate remain diagnostic. '
        'KV pools are recorded per rank; capacity differences and separate cold launches limit causal interpretation. '
        f'Blocked done marker present: {(folder / "blocked/done.json").is_file()}. '
        f'Driver SHA256: {run.sha(Path(__file__))}. Model revision: {run.read(original / "manifest.json")["model_revision"]}. '
        'Raw requests, hashes and logs remain private.\n')
    if mid == 'v41flash13':
        from model_native_sampling_flash import sampling_rows
        write_csv(out / 'sampling-startup.csv', sampling_rows(folder / 'blocked'))
        with (out / 'provenance.md').open('a') as fp:
            fp.write('Flash13 lower sampling variant. Effective all-rank initial/TRACK=2, windows=32/16, '
                     'and matched capacity pools are required; actual sampling and search counts are reported.\n')
    print(json.dumps(row))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'report'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', choices=CASES, required=True)
    parser.add_argument('--until')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'run':
        def interrupted(*_):
            raise TimeoutError('Blocked arm interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            execute(args.root, args.model, run.deadline(args.until))
        except Exception as exc:
            folder = paths(args.root, args.model)[1]
            if folder.exists():
                run.event(folder, 'failed', trial='blocked', reason=type(exc).__name__)
            raise
    else:
        report(args.root, args.model, args.out)
