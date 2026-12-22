"""Recheck the formal coverage table against retained actual client and rank logs."""
import argparse
import csv
import json
import math
from pathlib import Path

from client import agreement
from engine import audit
from model_commit_progress import actual_requests, commit_bounds
from model_formal_arm_report import evidence, write_csv


def read_json(path):
    return json.loads(path.read_text())


def verify(private, coverage, out):
    rows, windows = [], []
    with (coverage / 'summary.csv').open() as stream:
        coverage_rows = list(csv.DictReader(stream))
    for entry in coverage_rows:
        source, domain = entry['source'], entry['domain']
        qwen = entry['model'].startswith('Qwen')
        if qwen:
            folder = private / f'q235-independent-{domain}-256-post-kv' / 'runs'
            native, aero = (folder / f'prefill-{domain}-01-{arm}' for arm in ('identity', 'aero'))
            repeat = None
            metadata = [read_json(p / 'done.json') for p in (native, aero)]
            fields = ('model_id', 'model_revision', 'index_sha256', 'code_sha', 'ep', 'count',
                      'input_len', 'output_len', 'scenario', 'concurrency')
        else:
            stem = source.removesuffix('-aero')
            folder = private / stem.removesuffix('-' + domain).replace('-fixed-formal-', '-fixed-cohort-')
            native, repeat, aero = (folder / f'{domain}-{arm}' for arm in ('identity', 'repeat', 'aero'))
            metadata = [read_json(coverage.parent / f'{stem}-{arm}' / 'manifest.json') for arm in ('identity', 'repeat', 'aero')]
            fields = [key for key in metadata[0] if key not in ('method', 'canonical', 'original_rank', 'modern_aero')]
        if any(any(item[field] != metadata[0][field] for field in fields) for item in metadata[1:]):
            raise ValueError(f'{source}: frozen model, workload, or source metadata differs')

        n_summary, n_records, _, _, _ = actual_requests(native)
        a_summary, a_records, _, start, _ = actual_requests(aero)
        count = len(a_records)
        if a_summary['workload_sha256'] != n_summary['workload_sha256']:
            raise ValueError(f'{source}: workload digest differs')
        identical = round(count * agreement(a_records, n_records))
        repeat_identity, aero_repeat = '', ''
        if repeat is not None:
            r_summary, r_records, _, _, _ = actual_requests(repeat)
            if r_summary['workload_sha256'] != n_summary['workload_sha256']:
                raise ValueError(f'{source}: repeat workload digest differs')
            repeat_identity = round(count * agreement(r_records, n_records))
            aero_repeat = round(count * agreement(a_records, r_records))

        actual = audit(aero / 'server.log', 'aero')
        rank_rows, rank_valid = evidence(aero, 'aero')
        commits = commit_bounds(aero / 'server.log', start)
        timed = [event for event in commits if event[3] is not None and event[3] >= 0
                 and event[4] <= a_summary['duration_s']]
        if not rank_valid or len(rank_rows) != 8 or not all(
            row['committed'] == len(commits) and row['committed_pairs'] == actual['committed_pairs']
            for row in rank_rows
        ):
            raise ValueError(f'{source}: incomplete actual rank transaction proof')
        if (count, identical, actual['commits'], actual['committed_pairs']) != tuple(
            int(entry[key]) for key in ('requests', 'exact_native_outputs', 'actual_aero_commits', 'actual_aero_pairs')
        ):
            raise ValueError(f'{source}: coverage counts disagree with actual records')
        if not all(math.isclose(count / summary['duration_s'], float(entry[key]), rel_tol=1e-9)
                   for summary, key in ((n_summary, 'native_req_s'), (a_summary, 'aero_observed_req_s'))):
            raise ValueError(f'{source}: measured throughput differs from coverage')

        for ordinal, pairs, cumulative, lower, upper in commits:
            windows.append(dict(source=source, ordinal=ordinal, pairs=pairs, cumulative_pairs=cumulative,
                                all_rank_commit_end_lower_s=lower, all_rank_commit_end_upper_s=upper,
                                completion_definitely_timed=(ordinal, pairs, cumulative, lower, upper) in timed))
        rows.append(dict(
            source=source, requests=count, native_aero_exact=identical,
            repeat_selected=repeat is not None, native_repeat_exact=repeat_identity,
            aero_repeat_exact=aero_repeat, native_client_valid=n_summary['valid'],
            aero_client_valid=a_summary['valid'], probes=a_summary['probes'],
            manifest_fields_match=True, matched_transaction_ranks=len(rank_rows),
            route_samples=actual['sampled_forwards'], planner_searches=actual['searches'],
            candidate_checks=actual['candidate_checks'], staging_skips=actual['staging_skips'],
            actual_commits=len(commits), actual_pairs=actual['committed_pairs'],
            definitely_timed_commits=len(timed), definitely_timed_pairs=sum(event[1] for event in timed)))

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'verification.csv', rows)
    write_csv(out / 'commit-windows.csv', windows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private', type=Path)
    parser.add_argument('coverage', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    verify(args.private, args.coverage, args.out)
