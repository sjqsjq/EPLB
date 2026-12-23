"""Bound Flash native AERO to a 32-step budget and at most eight live high-headroom layers."""
import argparse
import json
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

BUDGET = 32
LAYERS = 8
SESSION = '09'


def locations(root):
    private = (root / 'private').resolve()
    return private, private / 'v41flash-fixed-cohort-07', private / f'v41flash-fixed-cohort-{SESSION}'


def patch_runtime(source, target, legacy=False, layer_floor=None):
    if target.exists():
        raise FileExistsError('Preserve previously prepared runtime')
    shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    package = target / 'sglang/srt/managers/pb_oeplb'
    control, controller = package / 'modern.py', package / 'controller.py'
    if controller.is_symlink() or (not legacy and control.is_symlink()):
        raise ValueError('Policy files must be isolated copies')
    if not legacy:
        code = control.read_text()
        old = '    diagnostic = os.getenv("AERO_VERIFY_MIGRATION_BYTES") == "1"'
        if code.count(old) != 1:
            raise ValueError('Unexpected native policy source')
        # Heavy byte audits and the original one-pair/inverse mode are independent.
        code = code.replace(old, '    diagnostic = False  # Full bounded policy, optional weight byte audits.')
        code = code.replace('max_total_ops=1 if diagnostic else 300, min_swap_ops=1 if diagnostic else 8)',
                            f'max_total_ops={BUDGET}, min_swap_ops=8)')
        if f'max_total_ops={BUDGET}, min_swap_ops=8)' not in code:
            raise ValueError('Missing bounded policy budget')
        compile(code, str(control), 'exec')
        control.write_text(code)

    code = controller.read_text()
    if legacy:
        anchor = '        self.cfg = cfg'
        if code.count(anchor) != 1:
            raise ValueError('Unexpected legacy controller anchor')
        code = code.replace(anchor, f'        cfg.max_total_ops = {BUDGET}\n{anchor}')
    old = '            plan = build_swap_plan(work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)'
    if code.count(old) != 1:
        raise ValueError('Unexpected live planner anchor')
    restriction = '' if layer_floor is None else f' and i >= {layer_floor}'
    new = f'''            eligible = [i for i, allowed in enumerate(stats.eligible) if allowed{restriction}]
            selected = sorted(eligible, key=lambda i: (-stats.delta[i], i))[:{LAYERS}]
            capped_work = work.copy()
            capped_work[:] = 0
            capped_work[selected] = work[selected]
            plan = build_swap_plan(capped_work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)
            if self._rank == 0:
                layers = sorted(set(op.layer_id for op in plan.swaps))
                logger.info("[AERO-LOCAL067] window=%d budget=%d layer_cap={LAYERS} selected=%s planned_layers=%s",
                            self.window_count, self.cfg.max_total_ops,
                            " ".join(map(str, selected)), " ".join(map(str, layers)))
'''
    code = code.replace(old, new.rstrip('\n'))
    compile(code, str(controller), 'exec')
    controller.write_text(code)
    files = ('controller.py',) if legacy else ('modern.py', 'controller.py')
    return {name: run.sha(package / name) for name in files}


def prepare(root):
    private, original, folder = locations(root)
    if not run.read(original / 'gate.json')['passed']:
        raise ValueError('Missing validated previous fixed diagnostic')
    if folder.exists():
        raise FileExistsError('Preserve previous low-budget session')
    folder.mkdir()
    original_config = run.read(original / 'cohorts.json')
    cohorts = list(range(40))
    if not set(cohorts).issubset(original_config['cohorts']):
        raise ValueError('Previous fixed reference lacks contiguous Prover prefix')
    config = dict(cohorts=cohorts, traced=[c for c in original_config['traced'] if c in cohorts])
    run.write(folder / 'cohorts.json', config)
    established = run.read(original / 'manifest.json')
    launch = run.read(original / 'prover-aero/launch.json')
    fixed = patch_runtime(private / 'v41flash-fixed-cohort-runtime-07', folder / 'fixed-runtime')
    formal = patch_runtime(Path(launch['flags']['PYTHONPATH']), folder / 'formal-runtime')
    run.write(folder / 'manifest.json', dict(
        model='v41flash', model_revision=established['model_revision'],
        index_sha256=established['index_sha256'], runtime_version=established['runtime_version'],
        previous_fixed_reference=original.name, previous_formal_reference='v41flash-fixed-formal-07-prover',
        budget=BUDGET, layer_cap=LAYERS, fixed_policy_sha256=fixed, formal_policy_sha256=formal,
        source_formal_launch_sha256=run.sha(original / 'prover-aero/launch.json')))
    return folder


def effective_budget(path):
    ranks = set()
    for line in (path / 'server.log').open(errors='replace'):
        rank = engine._RANK.search(line)
        if rank and re.search(r'\[AERO\] TRACK: .*budget=32 min_swaps=8\b', line):
            ranks.add(int(rank[1]))
    return ranks == set(range(8))


def cap_evidence(path, layer_floor=None):
    rows = []
    for line in (path / 'server.log').open(errors='replace'):
        match = re.search(r'\[AERO-LOCAL067\] window=(\d+) budget=(\d+) layer_cap=(\d+) selected=(.*?) planned_layers=(.*)$', line)
        if match:
            selected = [int(x) for x in match[4].split()]
            planned = [int(x) for x in match[5].split()]
            row = dict(window=int(match[1]), budget=int(match[2]), layer_cap=int(match[3]),
                             selected_layers=len(selected), planned_layers=len(planned),
                             selected_ids=' '.join(map(str, selected)), planned_ids=' '.join(map(str, planned)),
                             within_cap=int(match[2]) == BUDGET and int(match[3]) == LAYERS
                             and len(set(selected)) <= LAYERS and set(planned).issubset(selected)
                             and (layer_floor is None or all(i >= layer_floor for i in selected)))
            if layer_floor is not None:
                row['physical_layer_floor'] = layer_floor
            rows.append(row)
    return rows


def fixed_gate(root, folder, original=None):
    if original is None:
        _, original, _ = locations(root)
    path = folder / 'aero'
    config = run.read(folder / 'cohorts.json')
    expected = len(config['cohorts']) * 8
    records = run.read(path / 'outputs.json') if (path / 'outputs.json').exists() else []
    actual_membership = traces(path)[3]
    tags = {('trace-' if i in config['traced'] else 'batch-') + str(i) for i in config['cohorts']}
    rows = []
    for arm in ('identity', 'repeat', 'blocked'):
        reference = original / arm
        reference_rows = [r for r in run.read(reference / 'outputs.json') if r['cohort'] in config['cohorts']]
        reference_membership = traces(reference)[3]
        exact = sum((a['index'], a['input_sha256'], a['output_sha256']) ==
                    (b['index'], b['input_sha256'], b['output_sha256'])
                    for a, b in zip(records, reference_rows))
        matched = sum(tag in actual_membership and tag in reference_membership
                      and actual_membership[tag] == reference_membership[tag]
                      and all(all(v is not None for v in step) for step in actual_membership[tag])
                      for tag in tags)
        rows.append(dict(reference=arm, expected_outputs=expected, actual_outputs=len(records),
                         matched_outputs=exact, expected_cohorts=len(tags), matched_global_cohorts=matched))
    audit = engine.audit(path / 'server.log', 'aero')
    ranks, rank_valid = evidence(path, 'aero')
    byrank = {r: {'byte': 0, 'map': 0, 'tensors': 0} for r in range(8)}
    atomic_count = 0
    commit_cohorts = []
    for line in (path / 'server.log').open(errors='replace'):
        atomic_count += int('[B300_COHORT_ATOMIC]' in line)
        rank = engine._RANK.search(line)
        if rank:
            counts = byrank[int(rank[1])]
            counts['byte'] += 'IPC byte audit passed' in line
            counts['map'] += 'published mapping audit passed' in line
            if 'IPC byte audit passed' in line and (match := re.search(r'tensors=(\d+)', line)):
                counts['tensors'] += int(match[1])
            if rank[1] == '0' and (commit := engine._COMMIT.search(line)) and 0 < atomic_count <= len(config['cohorts']):
                commit_cohorts.append(dict(cohort=config['cohorts'][atomic_count-1], pairs=int(commit[1]),
                                           cumulative_pairs=int(commit[3]),
                                           subsequent_submitted_cohorts=len(config['cohorts'])-atomic_count))
    for row in ranks:
        row.update(byte_audits=byrank[row['rank']]['byte'], map_audits=byrank[row['rank']]['map'],
                   byte_audited_tensors=byrank[row['rank']]['tensors'])
    layer_floor = run.read(folder / 'manifest.json').get('physical_layer_floor')
    windows = cap_evidence(path, layer_floor=layer_floor)
    passed = bool((path / 'done.json').exists() and effective_budget(path)
                  and rank_valid and audit['active'] and audit['searches']
                  and audit['sampled_forwards'] and audit['commits'] and not audit['staging_skips']
                  and len(actual_membership) == len(tags) and atomic_count == len(tags)
                  and len(commit_cohorts) == audit['commits']
                  and any(row['subsequent_submitted_cohorts'] > 0 for row in commit_cohorts)
                  and all(r['actual_outputs'] == r['matched_outputs'] == expected
                          and r['matched_global_cohorts'] == len(tags) for r in rows)
                  and all(r['byte_audits'] == r['map_audits'] == r['committed'] for r in ranks)
                  and windows and all(r['within_cap'] for r in windows))
    write_csv(folder / 'fixed-verification.csv', rows)
    write_csv(folder / 'fixed-rank-evidence.csv', ranks)
    write_csv(folder / 'fixed-policy-windows.csv', windows)
    write_csv(folder / 'fixed-commit-cohorts.csv', commit_cohorts)
    run.write(folder / 'gate.json', dict(passed=passed, scope='actual_fixed_native_prefix',
              actual_commits=audit['commits'], committed_pairs=audit['committed_pairs'],
              route_samples=audit['sampled_forwards'], planner_searches=audit['searches'],
              staging_skips=audit['staging_skips']))
    return passed


def formal(root, folder, end, verify_startup=None, domain="prover", extra_flags=None):
    private, original, _ = locations(root)
    if not run.read(folder / 'gate.json')['passed']:
        raise ValueError('Bounded fixed correctness gate failed')
    for arm in ('identity', 'repeat'):
        (folder / f'{domain}-{arm}').symlink_to(original / f'{domain}-{arm}', target_is_directory=True)
    prior = run.read(original / f'{domain}-aero/launch.json')
    cmd, flags = prior['argv'], prior['flags']
    flags['PYTHONPATH'] = str(folder / 'formal-runtime')
    if extra_flags:
        flags.update(extra_flags)
    if flags.get('AERO_VERIFY_MIGRATION_BYTES') != '0' or flags.get('AERO_VERIFY_NATIVE_RANK') != '0':
        raise ValueError('Heavy trace flags are forbidden in formal run')
    stream = private / f'v41flash-fixed-formal-input-01/{domain}-4096-1024-1.jsonl'
    if client.prepare(stream)[1]['workload_sha256'] != prior['workload_sha256']:
        raise ValueError('Frozen workload differs')
    dest = folder / f'{domain}-aero'
    dest.mkdir()
    run.write(dest / 'launch.json', prior)
    run.event(folder, 'starting', trial=f'{domain}-aero')
    port = int(cmd[cmd.index('--port') + 1])
    url = f'http://127.0.0.1:{port}'
    with (dest / 'server.log').open('wb') as log:
        proc = subprocess.Popen(cmd, env=dict(os.environ, **flags), stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            modern.ready(proc, url, root / 'models/v41flash', min(end - 2700, time.time() + 480), dest / 'server.log')
            if not effective_budget(dest) or (verify_startup is not None and not verify_startup(dest)):
                raise RuntimeError('All-rank effective policy evidence missing')
            run.event(folder, 'measuring', trial=f'{domain}-aero')
            with (dest / 'client.log').open('w') as fp:
                subprocess.run([sys.executable, str(run.HERE / 'client.py'), '--requests', str(stream),
                                '--url', url, '--concurrency', '128', '--probes', '4', '--out', str(dest),
                                '--reference', str(folder / f'{domain}-identity')], stdout=fp,
                               stderr=subprocess.STDOUT, check=True, timeout=min(600, end - 2700 - time.time()))
        finally:
            run.stop(proc)
            run.write(dest / 'audit.json', engine.audit(dest / 'server.log', 'aero'))
    windows = cap_evidence(dest)
    write_csv(folder / 'formal-policy-windows.csv', windows)
    if not windows or not all(row['within_cap'] for row in windows):
        raise RuntimeError('Formal bounded policy evidence missing or invalid')
    run.write(dest / 'done.json', dict(completed=True))
    run.event(folder, 'done', trial=f'{domain}-aero')


def report_fixed(folder, out, reference='Flash deterministic native DeepEP', scope='first 40 contiguous pinned Prover cohorts'):
    out.mkdir(parents=True, exist_ok=False)
    for name in ('cohorts.json', 'manifest.json', 'gate.json', 'fixed-verification.csv',
                 'fixed-rank-evidence.csv', 'fixed-policy-windows.csv', 'fixed-commit-cohorts.csv'):
        source = folder / name
        if source.is_file():
            shutil.copyfile(source, out / name)
    (out / 'provenance.md').write_text(
        f'{reference} fixed diagnostic with a 32-step per-window '
        'planner budget and no more than eight layers selected by current padded peak headroom. '
        f'Reuses the prior actual native Identity, Repeat and blocked references for {scope}; '
        'global rank membership and ordered '
        'input/output identity are verified against each. Actual routed weight bytes, mapping, '
        'eight-rank transactions and real policy window layer caps are checked. A failed '
        'gate does not authorize a formal measurement. Heavy byte/route diagnostics are '
        'excluded from formal service timing. Raw traces remain private.\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'fixed', 'formal', 'report', 'report-fixed'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--until')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    _, _, folder = locations(args.root)
    if args.action == 'prepare':
        prepare(args.root)
    elif args.action == 'report-fixed':
        report_fixed(folder, args.out)
    elif args.action == 'report':
        formal_report(args.root, 'v41flash', SESSION, 'prover', 'aero', args.out)
        if (folder / 'formal-policy-windows.csv').is_file():
            shutil.copyfile(folder / 'formal-policy-windows.csv', args.out / 'policy-windows.csv')
    else:
        def interrupted(*_):
            raise TimeoutError('Native budget arm interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        end = run.deadline(args.until)
        if end - time.time() < 8100:
            raise RuntimeError('Startup reserve reached')
        if args.action == 'fixed':
            manifest = run.read(folder / 'manifest.json')
            manifest['driver_sha256_at_execution'] = run.sha(Path(__file__))
            run.write(folder / 'manifest.json', manifest)
            config = run.read(folder / 'cohorts.json')
            fixed_args = SimpleNamespace(root=args.root, model='v41flash', session=SESSION, port=31400,
                                         reduction='native', pinned=True, flash_deterministic=True)
            stream = locations(args.root)[0] / 'v41flash-dual-input-01/prover_book-2048-1024-1.jsonl'
            try:
                one_arm(fixed_args, folder, folder / 'fixed-runtime', 'aero', config, stream, end)
            except Exception:
                if (folder / 'aero/server.log').is_file():
                    fixed_gate(args.root, folder)
                raise
            if not fixed_gate(args.root, folder):
                raise RuntimeError('Native bounded fixed output or real migration gate failed')
        else:
            formal(args.root, folder, end)


if __name__ == '__main__':
    main()
