"""Compare the actual completion trajectories after the final all-rank commit."""
import argparse
import bisect
import csv
from pathlib import Path

from client import agreement
from model_commit_progress import actual_requests, commit_bounds
from model_formal_arm_report import write_csv


def report(private, coverage, output):
    with (coverage / 'summary.csv').open() as stream:
        entries = list(csv.DictReader(stream))
    with (coverage / 'verification.csv').open() as stream:
        verification = {row['source']: row for row in csv.DictReader(stream)}

    rows = []
    for entry in entries:
        source, domain = entry['source'], entry['domain']
        qwen = entry['model'].startswith('Qwen')
        if qwen:
            folder = private / f'q235-independent-{domain}-256-post-kv' / 'runs'
            paths = {arm: folder / f'prefill-{domain}-01-{arm}' for arm in ('identity', 'aero')}
        else:
            folder = private / source.removesuffix(f'-{domain}-aero').replace('-fixed-formal-', '-fixed-cohort-')
            paths = {arm: folder / f'{domain}-{arm}' for arm in ('identity', 'repeat', 'aero')}

        aero_summary, aero_records, aero_times, start, _ = actual_requests(paths['aero'])
        if not (paths['aero'] / 'audit.json').is_file():
            raise ValueError(f'{source}: missing AERO audit')
        events = commit_bounds(paths['aero'] / 'server.log', start)
        ordinal, _, cumulative, lower, upper = events[-1]
        if not 0 <= lower < upper <= aero_summary['duration_s']:
            raise ValueError(f'{source}: final commit not definitely in measurement')
        if (ordinal, cumulative) != (int(entry['actual_aero_commits']), int(entry['actual_aero_pairs'])):
            raise ValueError(f'{source}: final transaction differs from coverage')
        first = bisect.bisect_right(aero_times, upper) + 1
        count = len(aero_times)
        aero_last_send = max(row['start_s'] for row in aero_records)
        aero_drain = bisect.bisect_right(aero_times, aero_last_send)

        for arm, path in paths.items():
            if arm == 'aero':
                continue
            if not all((path / name).is_file() for name in ('done.json', 'audit.json')):
                raise ValueError(f'{source}: missing {arm} completion evidence')
            summary, records, times, _, _ = actual_requests(path)
            if summary['workload_sha256'] != aero_summary['workload_sha256']:
                raise ValueError(f'{source}: different frozen workload')
            exact = round(count * agreement(aero_records, records))
            proof = verification[source]
            expected = proof['native_aero_exact' if arm == 'identity' else 'aero_repeat_exact']
            if exact != int(expected):
                raise ValueError(f'{source}: output agreement differs from coverage verification')
            last_send = max(row['start_s'] for row in records)
            drain = bisect.bisect_right(times, last_send)
            common_drain = min(aero_drain, drain)
            if not 1 <= first < common_drain < count:
                raise ValueError(f'{source}: no common post-commit pre-drain interval')

            lag_first = aero_times[first - 1] - times[first - 1]
            lag_drain = aero_times[common_drain - 1] - times[common_drain - 1]
            lag_last = aero_times[-1] - times[-1]
            increments = count - first
            aero_elapsed = aero_times[-1] - aero_times[first - 1]
            elapsed = times[-1] - times[first - 1]
            rows.append(dict(
                source=source, baseline=arm, scope=entry['scope'], exact_ordered_outputs=exact,
                aero_client_valid=aero_summary['valid'], baseline_client_valid=summary['valid'],
                final_commit=ordinal, cumulative_pairs=cumulative,
                final_commit_lower_s=lower, final_commit_upper_s=upper,
                first_post_commit_k=first, common_pre_drain_end_k=common_drain, final_k=count,
                aero_completion_rate_after_commit=increments / aero_elapsed,
                baseline_completion_rate_after_commit=increments / elapsed,
                aero_lag_first_s=lag_first, aero_lag_common_pre_drain_end_s=lag_drain,
                aero_lag_last_s=lag_last, added_lag_after_commit_s=lag_last - lag_first,
                added_lag_to_common_pre_drain_end_s=lag_drain - lag_first,
                added_lag_after_common_pre_drain_end_s=lag_last - lag_drain,
                aero_completed_at_last_send=aero_drain, baseline_completed_at_last_send=drain,
                aero_actual_last_send_to_last_completion_s=aero_times[-1] - aero_last_send,
                baseline_actual_last_send_to_last_completion_s=times[-1] - last_send,
            ))

    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private', type=Path)
    parser.add_argument('coverage', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report(args.private, args.coverage, args.output)
