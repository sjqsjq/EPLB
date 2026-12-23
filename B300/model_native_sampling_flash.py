"""Independent Flash native lower-sampling and longer-cadence controls."""
import argparse
import os
from pathlib import Path
import re
import shutil
import signal
from types import SimpleNamespace
import time

import engine
import run
from model_fixed_cohort import one_arm
from model_native_budget_flash import formal, fixed_gate, report_fixed
from model_formal_arm_report import report as formal_report, write_csv


VARIANTS = {'10': (16, 8), '11': (32, 16), '12': (16, 8), '13': (32, 16)}
STRIDE = 2


def paths(root, session):
    private = (root / 'private').resolve()
    return private, private / 'v41flash-fixed-cohort-09', private / f'v41flash-fixed-cohort-{session}'


def patch(source, target, regular, recovery, fix_initial=False):
    shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
    package = target / 'sglang/srt/managers/pb_oeplb'
    edits = {
        'modern.py': (
            'max_total_ops=32, min_swap_ops=8)',
            f'max_total_ops=32, min_swap_ops=8, sample_interval={STRIDE}, '
            f'regular_window={regular}, recovery_window={recovery})'),
        'paper_scheduler.py': (
            'return 4 if self.state == "QUIET" else 1',
            f'return 4 if self.state == "QUIET" else {STRIDE}'),
        'controller.py': (
            '                self._aero = PaperScheduler(self.ep_size, cfg.regular_window, cfg.recovery_window)',
            '                self._aero = PaperScheduler(self.ep_size, cfg.regular_window, cfg.recovery_window)\n'
            '                logger.info("[AERO-LOCAL067-SAMPLING] initial=%d track=%d regular=%d recovery=%d",\n'
            '                            self._sample_interval, self._aero.sample_interval,\n'
            '                            cfg.regular_window, cfg.recovery_window)'),
    }
    if fix_initial:
        edits['config.py'] = ('        self.sample_interval = 1\n', f'        self.sample_interval = {STRIDE}\n')
    hashes = {}
    for name, (old, new) in edits.items():
        path = package / name
        if path.is_symlink():
            raise ValueError('Policy patch requires an isolated file')
        code = path.read_text()
        if code.count(old) != 1:
            raise ValueError(f'Unexpected source anchor: {name}')
        code = code.replace(old, new)
        compile(code, str(path), 'exec')
        path.write_text(code)
        hashes[name] = run.sha(path)
    return hashes


def sampling_rows(path):
    rows = []
    for line in (path / 'server.log').open(errors='replace'):
        rank = engine._RANK.search(line)
        match = re.search(r'\[AERO-LOCAL067-SAMPLING\] initial=(\d+) track=(\d+) regular=(\d+) recovery=(\d+)', line)
        if rank and match:
            rows.append(dict(rank=int(rank[1]), initial=int(match[1]), track=int(match[2]),
                             regular=int(match[3]), recovery=int(match[4])))
    return rows


def active_sampling(path, session):
    regular, recovery = VARIANTS[session]
    rows = sampling_rows(path)
    return len(rows) == 8 and {r['rank'] for r in rows} == set(range(8)) and all(
        (r['initial'], r['track'], r['regular'], r['recovery']) == (STRIDE, STRIDE, regular, recovery)
        for r in rows)


def prepare(root, session):
    _, previous, folder = paths(root, session)
    if not run.read(previous / 'gate.json')['passed'] or not (previous / 'prover-aero/done.json').is_file():
        raise ValueError('Previous bounded native reference not complete')
    folder.mkdir()
    shutil.copyfile(previous / 'cohorts.json', folder / 'cohorts.json')
    regular, recovery = VARIANTS[session]
    fix_initial = session in ('12', '13')
    fixed = patch(previous / 'fixed-runtime', folder / 'fixed-runtime', regular, recovery, fix_initial)
    timed = patch(previous / 'formal-runtime', folder / 'formal-runtime', regular, recovery, fix_initial)
    metadata = run.read(previous / 'manifest.json')
    metadata.update(previous_bounded_reference=previous.name, track_sample_interval=STRIDE,
                    quiet_sample_interval=4, regular_window=regular, recovery_window=recovery,
                    initial_config_override_corrected=fix_initial,
                    fixed_sampling_policy_sha256=fixed, formal_sampling_policy_sha256=timed)
    run.write(folder / 'manifest.json', metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'fixed', 'formal', 'report', 'report-fixed'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--session', choices=VARIANTS, required=True)
    parser.add_argument('--until')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    private, _, folder = paths(args.root, args.session)
    if args.action == 'prepare':
        prepare(args.root, args.session)
    elif args.action == 'report-fixed':
        report_fixed(folder, args.out)
        if (folder / 'aero/server.log').is_file():
            write_csv(args.out / 'sampling-startup.csv', sampling_rows(folder / 'aero'))
        with (args.out / 'provenance.md').open('a') as fp:
            fp.write(f'Lower sample interval {STRIDE} in TRACK/RECOVER, quiet interval four; '
                     f'regular/recovery windows {VARIANTS[args.session]}. '
                     'Effective startup settings are required on all eight ranks.\n')
    elif args.action == 'report':
        formal_report(args.root, 'v41flash', args.session, 'prover', 'aero', args.out)
        if (folder / 'formal-policy-windows.csv').is_file():
            shutil.copyfile(folder / 'formal-policy-windows.csv', args.out / 'policy-windows.csv')
        if (folder / 'prover-aero/server.log').is_file():
            write_csv(args.out / 'sampling-startup.csv', sampling_rows(folder / 'prover-aero'))
        with (args.out / 'provenance.md').open('a') as fp:
            fp.write(f'Effective all-rank lower sampling startup: {active_sampling(folder / "prover-aero", args.session)}. '
                     f'Regular/recovery windows {VARIANTS[args.session]}, native cap8 and 32-step budget preserved.\n')
    else:
        def interrupted(*_):
            raise TimeoutError('Sampling arm interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        end = run.deadline(args.until)
        if end - time.time() < 8100:
            raise RuntimeError('Startup reserve reached')
        if args.action == 'fixed':
            config = run.read(folder / 'cohorts.json')
            metadata = run.read(folder / 'manifest.json')
            metadata['sampling_driver_sha256_at_execution'] = run.sha(Path(__file__))
            run.write(folder / 'manifest.json', metadata)
            fixed_args = SimpleNamespace(root=args.root, model='v41flash', session=args.session,
                                         port=31400, reduction='native', pinned=True, flash_deterministic=True)
            stream = private / 'v41flash-dual-input-01/prover_book-2048-1024-1.jsonl'
            one_arm(fixed_args, folder, folder / 'fixed-runtime', 'aero', config, stream, end)
            passed = fixed_gate(args.root, folder) and active_sampling(folder / 'aero', args.session)
            gate = run.read(folder / 'gate.json')
            gate.update(passed=passed, all_rank_sampling_verified=active_sampling(folder / 'aero', args.session))
            run.write(folder / 'gate.json', gate)
            if not passed:
                raise RuntimeError('Lower sampling native fixed gate failed')
        else:
            formal(args.root, folder, end, verify_startup=lambda path: active_sampling(path, args.session))


if __name__ == '__main__':
    main()
