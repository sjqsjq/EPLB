"""Report actual synchronized eight-rank sparse/full prototype measurements."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def write(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def report(raw, out):
    summary, detail = [], []
    for path in sorted(raw.glob('*.json')):
        ranks = json.loads(path.read_text())
        if {r['rank'] for r in ranks} != set(range(8)):
            raise ValueError('Actual rank coverage incomplete')
        base=dict(scenario=ranks[0]['scenario'],source_rows_per_rank=ranks[0]['rows'],hidden=ranks[0]['hidden'],fused_metadata=ranks[0].get('fused_metadata',False))
        counts={key:sum(r[key] for r in ranks) for key in ('moved_slots','routed_slots','original_groups','output_elements','full_native_mismatches','sparse_native_mismatches','sparse_full_mismatches')}
        measured=all(len(r.get('measurements',[]))==10 for r in ranks)
        row=dict(**base,**counts,moved_fraction=counts['moved_slots']/counts['routed_slots'],completed_timing=measured)
        timing={}
        if measured:
            for mode in ('full','sparse'):
                for metric in ('gpu_ms','host_ms'):
                    vals=[]
                    for i in range(5):
                        samples=[next(m[metric] for m in rank['measurements'] if m['iteration']==i and m['mode']==mode) for rank in ranks]
                        vals.append(max(samples))
                    timing[f'{mode}_median_max_rank_{metric}']=median(vals)
            row.update(timing,full_over_sparse_gpu_ratio=timing['full_median_max_rank_gpu_ms']/timing['sparse_median_max_rank_gpu_ms'],
                       full_over_sparse_host_ratio=timing['full_median_max_rank_host_ms']/timing['sparse_median_max_rank_host_ms'])
            for rank in ranks:
                detail.extend(dict(**base,rank=rank['rank'],**measurement) for measurement in rank['measurements'])
        else:
            for key in ('full_median_max_rank_gpu_ms','full_median_max_rank_host_ms','sparse_median_max_rank_gpu_ms','sparse_median_max_rank_host_ms','full_over_sparse_gpu_ratio','full_over_sparse_host_ratio'):
                row[key]=''
        summary.append(row)
    if not summary:raise ValueError('No actual cases available')
    out.mkdir(parents=True,exist_ok=True)
    write(out/'summary.csv',summary)
    if detail:write(out/'rank-iterations.csv',detail)
    (out/'provenance.md').write_text('Actual eight-rank B300 timings using the same physical DeepEP dispatch handle, synthetic V3-shaped BF16 expert contributions, mixed original rank groups, and identical inputs per compared mode. The full reconstruction performs one slot combine per top-k plus original group gather; the sparse prototype exchanges moved slots to the original owner with variable split NCCL collectives and returns grouped native partials. All actual outputs are checked against native direct and full before timing. Verification and additional duplicate checks are disabled during timing. Dynamic counts, metadata exchange, tensor grouping and native gather are included. Timed runs use two warmups and five alternating iterations; aggregate is median of per-iteration maximum across all eight ranks. CUDA-event elapsed and host elapsed are reported separately. When fused_metadata is true, wire metadata/weights/values are packed losslessly per exchange, groups are keyed by a scalar original source index, and the source scatters partials into a dense rank-major buffer before sequential rank additions. This is a synthetic prototype reduction-path comparison, without model execution or physical weight migration.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();report(a.raw,a.out)
