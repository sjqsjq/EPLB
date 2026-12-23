"""Independent Flash Book native continuation of a verified Prover policy."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import signal
import time
from types import SimpleNamespace

import run
from model_fixed_cohort import one_arm
from model_native_budget_flash import fixed_gate, formal, report_fixed
from model_native_sampling_flash import active_sampling, sampling_rows
from model_formal_arm_report import report as formal_report, write_csv


SESSION = '14'
CANDIDATES = ('09', '12', '13')


def paths(root):
    private = (root / 'private').resolve()
    return private, private / 'v41flash-fixed-cohort-07', private / f'v41flash-fixed-cohort-{SESSION}'


def prepare(root, repo):
    private, original, folder = paths(root)
    choices = []
    for session in CANDIDATES:
        prior = private / f'v41flash-fixed-cohort-{session}'
        report = repo / 'B300/results' / f'v41flash-fixed-formal-{session}-prover-aero/summary.csv'
        if not report.is_file() or not (prior / 'gate.json').is_file():
            continue
        with report.open() as stream:
            row = next(csv.DictReader(stream))
        if (row['scope'] == 'validated_online' and row['exact_outputs'] == '4096'
                and run.read(prior / 'gate.json')['passed']
                and (prior / 'prover-aero/done.json').is_file()):
            choices.append(dict(session=session, observed_req_s=float(row['observed_requests_per_s']),
                                actual_commits=int(row['actual_commits']), actual_pairs=int(row['actual_pairs'])))
    if not choices:
        raise RuntimeError('No independently verified Prover policy candidate')
    selected = max(choices, key=lambda row: row['observed_req_s'])['session']
    previous = private / f'v41flash-fixed-cohort-{selected}'
    folder.mkdir()
    old_config = run.read(original / 'cohorts.json')
    cohorts = list(range(128, 168))
    if not set(cohorts).issubset(old_config['cohorts']):
        raise ValueError('Incomplete actual Book fixed reference')
    run.write(folder / 'cohorts.json', dict(cohorts=cohorts,
              traced=[c for c in old_config['traced'] if c in cohorts]))
    for name in ('fixed-runtime', 'formal-runtime'):
        shutil.copytree(previous / name, folder / name, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__'))
    manifest = run.read(previous / 'manifest.json')
    manifest.update(selected_prover_session=selected, candidate_prover_results=choices,
                    selection_rule='highest observed throughput among exact native Prover candidates 09/12/13',
                    fixed_reference='v41flash-fixed-cohort-07 Book prefix',
                    formal_reference='v41flash-fixed-formal-07 Book native Identity/Repeat',
                    driver_sha256_at_preparation=run.sha(Path(__file__)))
    run.write(folder / 'manifest.json', manifest)


def verified_sampling(path, selected):
    return selected == '09' or active_sampling(path, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'fixed', 'formal', 'report-fixed', 'report'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--repo', type=Path, default=run.ROOT)
    parser.add_argument('--until')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    private, _, folder = paths(args.root)
    if args.action == 'prepare':
        prepare(args.root, args.repo)
        return
    selected = run.read(folder / 'manifest.json')['selected_prover_session']
    if args.action == 'report-fixed':
        report_fixed(folder, args.out, scope='first 40 contiguous pinned Book cohorts')
        if selected != '09' and (folder / 'aero/server.log').is_file():
            write_csv(args.out / 'sampling-startup.csv', sampling_rows(folder / 'aero'))
    elif args.action == 'report':
        formal_report(args.root, 'v41flash', SESSION, 'book', 'aero', args.out)
        if (folder / 'formal-policy-windows.csv').is_file():
            shutil.copyfile(folder / 'formal-policy-windows.csv', args.out / 'policy-windows.csv')
        if selected != '09' and (folder / 'book-aero/server.log').is_file():
            write_csv(args.out / 'sampling-startup.csv', sampling_rows(folder / 'book-aero'))
    else:
        def interrupted(*_):
            raise TimeoutError('Native Book arm interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        end = run.deadline(args.until)
        if end - time.time() < 8100:
            raise RuntimeError('Startup reserve reached')
        if args.action == 'fixed':
            config = run.read(folder / 'cohorts.json')
            fixed_args = SimpleNamespace(root=args.root, model='v41flash', session=SESSION, port=31400,
                                         reduction='native', pinned=True, flash_deterministic=True)
            stream = private / 'v41flash-dual-input-01/prover_book-2048-1024-1.jsonl'
            one_arm(fixed_args, folder, folder / 'fixed-runtime', 'aero', config, stream, end)
            passed = fixed_gate(args.root, folder) and verified_sampling(folder / 'aero', selected)
            gate = run.read(folder / 'gate.json')
            gate.update(passed=passed, selected_prover_session=selected)
            run.write(folder / 'gate.json', gate)
            if not passed:
                raise RuntimeError('Native Book fixed correctness failed')
        else:
            formal(args.root, folder, end, verify_startup=lambda path: verified_sampling(path, selected), domain='book')


if __name__ == '__main__':
    main()
