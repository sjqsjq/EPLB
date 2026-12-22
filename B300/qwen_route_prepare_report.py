"""Verify the same-source startup route SUM diagnostic pair."""
import argparse
import csv
import math
import re
import statistics
from pathlib import Path

if __package__:
    from . import qwen_extended_variant as variant, qwen_host_trace_report as trace
    from . import qwen_prover_book_capacity as capacity, qwen_variant_report as report
else:
    import qwen_extended_variant as variant
    import qwen_host_trace_report as trace
    import qwen_prover_book_capacity as capacity
    import qwen_variant_report as report

pb, run = variant.pb, variant.run
PROBE = re.compile(r'\[AERO-ROUTE-PREPARE\] rows=(\d+) elements=(\d+) backend=(\w+) group=(\w+) members=([\d,]+) first_host_ms=([\d.]+) second_host_ms=([\d.]+) verify_host_ms=([\d.]+) total_host_ms=([\d.]+) zero_verified=1 samples=0 totals_zero=1')


def prepare_rows(path):
    rows = []
    first_forward = set()
    for line in (path / 'server.log').open(errors='replace'):
        if '[AERO-FORWARD-END]' in line:
            rank = pb.engine._RANK.search(line)
            if rank:
                first_forward.add(int(rank[1]))
        if m := PROBE.search(line):
            rank = pb.engine._RANK.search(line)
            pb.check(rank is not None and int(rank[1]) not in first_forward, 'Preparation followed a sampled forward')
            size, elements, backend, group, members, first, second, verify, total = m.groups()
            rows.append(dict(rank=int(rank[1]), rows=int(size), elements=int(elements),
                             backend=backend, group=group, members=members,
                             first_host_ms=float(first), second_host_ms=float(second),
                             verify_host_ms=float(verify), total_host_ms=float(total)))
    return rows


def first_sample_clock(folder, arm):
    with (folder / 'finish_samples.csv').open() as fp:
        finishes = list(csv.DictReader(fp))
    with (folder / 'window_phases.csv').open() as fp:
        phases = list(csv.DictReader(fp))
    rows = []
    for rank in range(8):
        for window in (1, 2):
            samples = [r for r in finishes if int(r['rank']) == rank and int(r['window']) == window]
            intervals = [r for r in phases if int(r['rank']) == rank and int(r['window']) == window]
            pb.check([int(r['forward']) for r in samples] == list(range(16*(window-1)+1,16*window+1)), 'Sampling clock advanced or duplicated')
            pb.check(all(float(r['entry_ms']) <= float(r['begin_ms']) <= float(r['end_ms']) for r in samples), 'Invalid sample timing')
            pb.check(len({r['op'] for r in intervals}) == len(intervals) and all(float(a['end_ms']) <= float(b['start_ms']) for a,b in zip(intervals,intervals[1:])), 'Duplicate or overlapping window phases')
            rows.append(dict(arm=arm,rank=rank,window=window,first_forward=samples[0]['forward'],last_forward=samples[-1]['forward'],
                             sealed_before_client=sum(int(r['sealed']) for r in samples if float(r['end_ms'])<=0),
                             sealed_during_client=sum(int(r['sealed']) for r in samples if float(r['entry_ms'])>=0),
                             sealed_crossing_client_start=sum(int(r['sealed']) for r in samples if float(r['entry_ms'])<0<float(r['end_ms'])),
                             phase_count=len(intervals)))
    return rows


def compare(control, prepared, out):
    baseline, baseline_events, baseline_info, baseline_manifest = None, None, None, None
    summaries, preparations, sampling = [], [], []
    for folder, name in ((control, 'control'), (prepared, 'prepared')):
        info = run.read(folder / 'variant.json')
        manifest = run.read(folder / 'manifest.json')
        expected = variant.variant_flags('round-window-prepare-control' if name == 'control' else 'round-window-prepare-8')
        pb.check(info['flags'] == expected, 'Unexpected startup diagnostic flags')
        path = folder / 'runs/prefill-prover_book-01-aero'
        record = variant.export.read_run(path / 'done.json')
        row = record[0]
        pb.verify_service(path, row, concurrency=128)
        events = pb.timings(path, row)
        variant.audit_bytes(path, row['commits'])
        if name == 'control':
            baseline, baseline_events, baseline_info, baseline_manifest = record, events, info, manifest
        else:
            pb.check(manifest['code_sha'] == baseline_manifest['code_sha'] and manifest['config'] == baseline_manifest['config'], 'Source or deployment differs')
            pb.check(info['patch_sha256'] == baseline_info['patch_sha256'], 'Runtime patch differs')
            pb.check(variant.output_agreement(record, baseline, events, baseline_events) == 8192, 'Same-source outputs differ')
        probe = prepare_rows(path)
        if name == 'control':
            pb.check(not probe, 'Control performed startup probe')
        else:
            pb.check(len(probe) == 8 and {r['rank'] for r in probe} == set(range(8)), 'Incomplete startup probe')
            pb.check(all(r['rows'] == 8 and r['elements'] == 96264 and r['backend'] == 'nccl' and r['group'] == 'world' and r['members'] == '0,1,2,3,4,5,6,7' for r in probe), 'Startup probe differs from original observed route SUM')
            preparations.extend(probe)
        trace.report(folder, out / name)
        sampling.extend(first_sample_clock(out / name, name))
        first_window = next(r for r in (dict(zip(variant.export.WINDOW_FIELDS, values)) for values in variant.export.window_rows(path,row)) if r['window'] == 1)
        with (out / name / 'route_chunks.csv').open() as fp:
            chunks = [r for r in csv.DictReader(fp) if r['chunk'] == '1']
        with (out / name / 'client_gap.csv').open() as fp:
            gap = float(next(csv.DictReader(fp))['max_completion_gap_ms'])
        kv, _ = capacity.read_arm(path, 'aero', concurrency=128)
        start_s = report.startup(folder, path, False, 0)[0]['start_to_measuring_s']
        first = sorted(e[2] for e in events[:768])
        all_ttft = sorted(e[2] for e in events)
        summaries.append(dict(arm=name, code_sha=row['code_sha'], requests=row['requests'], requests_per_s=row['requests_per_s'],
                              mean_ttft_ms=row['mean_ttft_ms'], p90_ttft_ms=all_ttft[math.ceil(.9*len(all_ttft))-1],
                              first768_mean_ttft_ms=statistics.mean(first), first768_p90_ttft_ms=first[math.ceil(.9*len(first))-1],
                              first768_max_completion_gap_ms=gap, startup_s=start_s,
                              min_kv_pool_tokens=kv['min_kv_pool_tokens'], max_kv_pool_tokens=kv['max_kv_pool_tokens'],
                              planner_first_window_samples=first_window['samples'], real_first_rows=chunks[0]['count'], real_first_elements=chunks[0]['elements'],
                              real_first_group=chunks[0]['group'], real_first_backend=chunks[0]['backend'],
                              real_first_shape_matches_probe=all(r['elements'] == '96264' and r['count'] == '8' and r['group'] == 'world' and r['backend'] == 'nccl' and r['members'] == '0,1,2,3,4,5,6,7' for r in chunks),
                              real_first_collective_host_min_ms=min(float(r['collective_host_ms']) for r in chunks),
                              real_first_collective_host_max_ms=max(float(r['collective_host_ms']) for r in chunks),
                              commits=row['commits'], committed_pairs=row['committed_pairs'], all_rank_byte_and_map_verified=True,
                              exact_same_source_outputs=8192))
    pb.save(out / 'summary.csv', list(summaries[0]), summaries)
    pb.save(out / 'startup_prepare.csv', list(preparations[0]), preparations)
    pb.save(out / 'sampling_clock.csv', list(sampling[0]), sampling)
    (out / 'provenance.md').write_text(
        '# Startup route SUM diagnostic pair\n\n'
        'Both arms use one identical traced source, frozen dual-domain input order, and explicit per-commit byte and map audit. '
        'Only startup preparation differs. Before real routing the prepared arm reduces the existing zero buffer slice twice, '
        'with the observed eight-row NCCL world SUM shape; a startup-only zero readback validates the probe. '
        'The startup probe logs zero message and totals before any sampled forward; the first two windows independently verify controller forward numbers 1–32 on all ranks in both arms, with sealed rows separated before, during and crossing client start. The raw and padded route accumulators and sampling counters remain untouched by preparation. The observed actual batch and eligible sample counts may vary. '
        'Startup-to-measurement and logged KV capacity are separate from client measurements. '
        'Per-rank host durations can include queueing and collective initialization or waits; they do not measure GPU idle time. '
        'Both arms are instrumented diagnostics with byte audits enabled; their rates are not formal timed comparisons. '
        'Check actual first real chunk shape before attributing a change to preparation. Raw logs remain private.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('prepared', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    compare(args.control, args.prepared, args.out)
