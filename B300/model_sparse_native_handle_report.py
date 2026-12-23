"""Report synchronized actual eight-rank original-handle sparse reduction timings."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


MODES = ('full', 'reused_handle', 'rebuilt_handle')


def write(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report(raw, out):
    summaries, rank_samples, paired = [], [], []
    for path in sorted(raw.glob('*.json')):
        reports = json.loads(path.read_text())
        if len(reports) != 8 or {row['rank'] for row in reports} != set(range(8)):
            raise ValueError('Incomplete actual eight-rank case')
        first = reports[0]
        modes = MODES + tuple(mode for mode in ('optimized_handle','optimized_counts')
                              if f'{mode}_native_mismatches' in first)
        base = dict(scenario=first['scenario'], source_rows_per_rank=first['rows'], hidden=first['hidden'])
        if 'source_rows_pattern' in first:
            base.update(source_rows_pattern=first['source_rows_pattern'],
                        actual_source_rows=' '.join(str(r['actual_source_rows']) for r in sorted(reports,key=lambda r:r['rank'])))
        values = dict(**base, output_elements=sum(row['output_elements'] for row in reports),
                      moved_slots=sum(row['moved_slots'] for row in reports),
                      routed_slots=sum(row['routed_slots'] for row in reports))
        measured = all(len(row.get('measurements', [])) == len(modes)*5 for row in reports)
        values['timed'] = measured
        for mode in modes:
            values[f'{mode}_native_mismatches'] = sum(row[f'{mode}_native_mismatches'] for row in reports)
            for metric in ('gpu_ms', 'host_ms'):
                samples = [
                    max(next(e[metric] for e in row['measurements'] if e['iteration'] == i and e['mode'] == mode)
                        for row in reports)
                    for i in range(5)
                ] if measured else []
                values[f'{mode}_median_max_rank_{metric}'] = median(samples) if samples else ''
        if measured:
            for mode in modes[1:]:
                for metric in ('gpu_ms', 'host_ms'):
                    values[f'{mode}_vs_full_pct_{metric}'] = 100*(
                        values[f'{mode}_median_max_rank_{metric}'] / values[f'full_median_max_rank_{metric}'] - 1)
            for i in range(5):
                samples = dict(**base, iteration=i)
                for mode in modes:
                    for metric in ('gpu_ms', 'host_ms'):
                        samples[f'{mode}_max_rank_{metric}'] = max(next(
                            e[metric] for e in row['measurements'] if e['mode'] == mode and e['iteration'] == i)
                            for row in reports)
                paired.append(samples)
            for row in reports:
                rank_samples.extend(dict(**base, rank=row['rank'], **e) for e in row['measurements'])
        else:
            for mode in modes[1:]:
                for metric in ('gpu_ms', 'host_ms'):
                    values[f'{mode}_vs_full_pct_{metric}'] = ''
        values['timed_output_mismatches'] = sum(e['mismatches'] for row in reports for e in row.get('measurements', []))
        summaries.append(values)
    if not summaries:
        raise ValueError('No completed native-handle cases')
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'summary.csv', summaries)
    write(out / 'rank-iterations.csv', rank_samples)
    write(out / 'paired-iterations.csv', paired)
    (out / 'provenance.md').write_text(
        'Actual eight-rank synthetic V3-shaped 7168-hidden BF16 reduction comparison. '
        'Same input, logical routes, physical mapping and expert values for compared paths. '
        'Full reconstruction is compared with moved-slot-only fused exchange, original '
        'group indexing, exact native local gather, and original DeepEP combine. '
        'Reused-handle timing is a lower bound with prior original-layout handle '
        'outside the measured path. Rebuilt-handle timing includes actual original-layout '
        'get_dispatch_layout and a 128-wide BF16 dummy dispatch in each measured iteration. '
        'All three results are compared elementwise with identity native direct, before '
        'timing and after each timed operation outside the measured CUDA/host interval. '
        'Two warmups and five rotated iterations; median of per-iteration maximum across '
        'all eight ranks. No actual model serving, weight migration or deployment claim.\n')
    if any('source_rows_pattern' in row for row in summaries):
        with (out / 'provenance.md').open('a') as stream:
            stream.write('Optimized handle cases additionally compare uniform and unequal/idle source ranks. '
                         'The optimized path uses real original handle lookup, moves only migrated expert values, '
                         'and a two-payload gather retaining native slot-order FP32 arithmetic and BF16 cast. '
                         'Its measured path includes actual logical-layout dummy dispatch and handle rebuild.\n')
    if any('optimized_counts_native_mismatches' in row for row in summaries):
        with (out / 'provenance.md').open('a') as stream:
            stream.write('The count-exchange variant uses fixed-size scatter counts and a combined host '
                         'copy of send/receive counts, removing the separate global sum collective. '
                         'The no-moved-route scenario exercises a globally empty migrated-slot payload.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    report(args.raw, args.out)
