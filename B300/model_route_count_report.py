"""Sanitized actual eight-rank route-counter data, correctness and paired timing evidence."""
import argparse
import json
from pathlib import Path
from statistics import median

import run
from model_formal_arm_report import write_csv


def report(raw,capture,out):
    ranks=json.loads((raw/'ranks.json').read_text())
    if len(ranks)!=8 or {r['rank'] for r in ranks}!=set(range(8)):
        raise ValueError('Incomplete actual rank evidence')
    ordered=sorted(ranks,key=lambda r:r['rank'])
    common=ordered[0]['actual_forwards']
    if not common or any(r['actual_forwards']!=common for r in ordered):
        raise ValueError('Actual captured forward identity differs across ranks')
    paired=[]
    for i in range(7):
        row={'iteration':i}
        for mode in ('original','fused'):
            samples=[next(x for x in r['measurements'] if x['iteration']==i and x['mode']==mode) for r in ordered]
            row[f'{mode}_max_gpu_ms']=max(x['gpu_ms'] for x in samples)
            row[f'{mode}_max_host_ms']=max(x['host_ms'] for x in samples)
            row[f'{mode}_mismatches']=sum(x['mismatches'] for x in samples)
        paired.append(row)
    orig=median(r['original_max_gpu_ms'] for r in paired)
    fused=median(r['fused_max_gpu_ms'] for r in paired)
    orig_host=median(r['original_max_host_ms'] for r in paired)
    fused_host=median(r['fused_max_host_ms'] for r in paired)
    exact=all(not (r['local_raw_mismatches'] or r['global_raw_mismatches'] or r['global_padded_mismatches'])
              and all(not e['raw_mismatches'] for e in r['edge_cases']) for r in ordered)
    exact=exact and all(not (r['original_mismatches'] or r['fused_mismatches']) for r in paired)
    fallback=all(any(e['case']=='noncontiguous' and not e['fused_selected'] for e in r['edge_cases']) for r in ordered)
    global_consistency=all((r['global_raw_assignments'],r['global_padded_rows'],r['window_samples'])==
                           (ordered[0]['global_raw_assignments'],ordered[0]['global_padded_rows'],ordered[0]['window_samples']) for r in ordered)
    summary=dict(actual_ranks=8,actual_forward_ids=' '.join(map(str,common)),actual_global_forwards=len(common),
                 actual_id_elements=sum(r['actual_ids'] for r in ordered),actual_layer_calls=sum(r['actual_layers'] for r in ordered),
                 fused_calls=sum(r['fused_calls'] for r in ordered),fallback_calls=sum(r['fallback_calls'] for r in ordered),
                 local_raw_exact=exact,global_raw_padded_exact=exact and global_consistency,edge_fallback_exact=exact and fallback,
                 global_raw_assignments=ordered[0]['global_raw_assignments'],global_padded_rows=ordered[0]['global_padded_rows'],
                 original_max_rank_gpu_median_ms=orig,fused_max_rank_gpu_median_ms=fused,gpu_duration_change_pct=100*(fused/orig-1),
                 original_max_rank_host_median_ms=orig_host,fused_max_rank_host_median_ms=fused_host,host_duration_change_pct=100*(fused_host/orig_host-1),
                 fused_faster_pairs=sum(r['fused_max_gpu_ms']<r['original_max_gpu_ms'] for r in paired),
                 strict_pass=bool(exact and fallback and global_consistency and sum(r['fused_calls'] for r in ordered)>0 and fused<orig))
    rank_rows=[];edge_rows=[];samples=[]
    for r in ordered:
        rank_rows.append({k:(' '.join(map(str,v)) if isinstance(v,list) else v) for k,v in r.items() if k not in ('measurements','edge_cases')})
        edge_rows.extend(dict(rank=r['rank'],**x) for x in r['edge_cases'])
        samples.extend(r['measurements'])
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'summary.csv',[summary])
    write_csv(out/'rank-evidence.csv',rank_rows)
    write_csv(out/'edge-cases.csv',edge_rows)
    write_csv(out/'paired-iterations.csv',paired)
    write_csv(out/'rank-iterations.csv',samples)
    metadata=run.read(capture/'manifest.json')
    actual=run.read(capture/'requests.json')
    metadata.update(actual_completed=sum('error' not in r for r in actual),actual_errors=sum('error' in r for r in actual),
                    captured_files=len(list((capture/'ids').glob('forward-*-rank-*.pt'))),
                    capture_source_file_sha256=run.sha(capture/'requests.json'))
    run.write(out/'manifest.json',metadata)
    (out/'provenance.md').write_text('Actual physical expert IDs captured privately during an independent short '
        'Flash13 collection-only native service on frozen real Prover inputs. All eight ranks use the same sampled '
        'forward IDs for baseline and fused histogram counts. The unchanged PaddingWorkAccumulator performs '
        'cross-rank SUM, per-forward min-token gating and 128-row alignment, with raw and padded equality '
        'checked on actual captures. Empty, invalid and noncontiguous edge inputs are separate synthetic checks. '
        'Seven rotated paired timings measure counting only, with target clears outside timing; use the '
        'median across per-iteration slowest actual rank. No model throughput benefit is inferred by this '
        'CUDA microbenchmark. Raw IDs and token hashes are private.\n')
    print(json.dumps(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',required=True,type=Path)
    p.add_argument('--capture',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();report(a.raw,a.capture,a.out)
