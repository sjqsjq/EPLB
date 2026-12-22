"""Reduce actual eight-rank synthetic cost iterations to reproducible per-mode bounds."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def report(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    detail, summary = [], []
    for path in sorted(raw.glob('rows-*.json')):
        ranks = json.loads(path.read_text())
        if {r['rank'] for r in ranks} != set(range(8)):
            raise ValueError('Incomplete actual rank results')
        rows = ranks[0]['source_rows']
        base = dict(source_rows_per_rank=rows, hidden=ranks[0]['hidden'], topk=ranks[0]['topk'])
        for record in ranks:
            if any(record[key] != value for key, value in [('source_rows', rows), ('hidden', base['hidden']), ('topk', base['topk'])]):
                raise ValueError('Inconsistent synthetic shapes')
            if len(record['measurements']) != 10:
                raise ValueError('Missing actual timing observations')
            for measurement in record['measurements']:
                detail.append(dict(**base, rank=record['rank'], received_rows=record['received_rows'], **measurement))
        modes = {}
        for mode in ('direct', 'reconstruction'):
            # Compare the slowest actual rank in each synchronized iteration.
            samples = [(max(m['gpu_ms'] for m in detail if m['source_rows_per_rank']==rows and m['mode']==mode and m['iteration']==i),
                        max(m['host_ms'] for m in detail if m['source_rows_per_rank']==rows and m['mode']==mode and m['iteration']==i)) for i in range(5)]
            modes[mode] = (median(v[0] for v in samples), median(v[1] for v in samples))
        summary.append(dict(**base, equal_elements=sum(r['equal_elements'] for r in ranks), differing_elements=sum(r['differing_elements'] for r in ranks),
                            direct_median_max_rank_gpu_ms=modes['direct'][0], reconstruction_median_max_rank_gpu_ms=modes['reconstruction'][0],
                            reconstruction_over_direct_gpu_ratio=modes['reconstruction'][0]/modes['direct'][0],
                            direct_median_max_rank_host_ms=modes['direct'][1], reconstruction_median_max_rank_host_ms=modes['reconstruction'][1],
                            reconstruction_over_direct_host_ratio=modes['reconstruction'][1]/modes['direct'][1]))
    if not summary:
        raise ValueError('No completed actual synthetic timing case')
    for name, records in [('summary.csv',summary),('rank-iterations.csv',detail)]:
        with (out/name).open('w',newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    (out/'provenance.md').write_text('Real eight-rank B300 DeepEP reduction measurements with synthetic V3-shaped BF16 contributions and original identity ownership. Both modes use the very same dispatched rows, weights, handle, and expert contributions. Elementwise validation precedes timed measurements; timed measurements disable verification, debug, and observers and exclude dispatch/expert computation. Two warmups per mode, five alternating timed iterations per mode. CUDA-event and host durations are recorded separately, with synchronization outside the start boundary. Reported aggregate is the median of the per-iteration maximum among eight ranks. Results isolate reduction path overhead for these synthetic shapes and do not measure actual model layer or service throughput. Only completed measured cases are included.\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    report(args.raw,args.out)
