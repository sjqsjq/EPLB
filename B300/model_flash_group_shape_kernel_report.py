"""Reduce actual paired grouped-GEMM rank timings to per-layer slowest-card comparisons."""
import argparse
import json
from pathlib import Path
from statistics import median

from model_formal_arm_report import write_csv
import run


def report(raw,out):
    out.mkdir(parents=True,exist_ok=False);data=run.read(raw.parent/'shapes.json');rows=[]
    for rank in range(8):
        records=run.read(raw/f'rank-{rank}.json')
        expected={(l,m,i) for l in range(40) for m in ('identity','static') for i in range(3)}
        if {(r['physical_layer'],r['mode'],r['iteration']) for r in records}!=expected or len(records)!=len(expected):raise ValueError('Incomplete actual rank timing grid')
        for r in records:
            counts=data['shapes'][r['mode']][r['physical_layer']][rank]
            if r['rank']!=rank or r['actual_aligned_rows']!=sum(counts) or r['actual_active_experts']!=sum(c>0 for c in counts):raise ValueError('Actual kernel shape differs from frozen independent input')
        rows.extend(records)
    write_csv(out/'rank-timing.csv',rows)
    paired=[];metrics=('gateup_gpu_ms','down_gpu_ms','paired_gemms_gpu_ms')
    for layer in range(40):
        for iteration in range(3):
            entry=dict(physical_layer=layer,iteration=iteration)
            for metric in metrics:
                old=max(r[metric] for r in rows if r['mode']=='identity' and r['physical_layer']==layer and r['iteration']==iteration)
                new=max(r[metric] for r in rows if r['mode']=='static' and r['physical_layer']==layer and r['iteration']==iteration)
                entry.update({metric+'_identity_max_rank':old,metric+'_static_max_rank':new,metric+'_change_pct':100*(new/old-1) if old else None})
            paired.append(entry)
    write_csv(out/'paired-layer.csv',paired)
    summary=[]
    for metric in metrics:
        medians=[median([r[metric+'_change_pct'] for r in paired if r['physical_layer']==layer]) for layer in range(40)]
        summary.append(dict(metric=metric,actual_layers=40,actual_iterations=3,median_layer_paired_change_pct=median(medians),
            improved_layers=sum(v<0 for v in medians),worst_layer_change_pct=max(medians),best_layer_change_pct=min(medians)))
    write_csv(out/'summary.csv',summary);run.write(out/'backend.json',run.read(raw/'backend.json'));run.write(out/'manifest.json',data['proof'])
    fp4=run.read(raw/'backend.json').get('actual_fp4_weight',False)
    precision='FP8 activation / packed FP4 weight' if fp4 else 'FP8'
    (out/'provenance.md').write_text(f'Actual paired eight-rank {precision} contiguous grouped GEMM kernel timings with original and frozen '
        'expert row shapes from the first independent native holdout forward. Real global raw counts are aligned128 before '
        f'applying the single-copy map. Same synthetic {precision} operands, native-style scale layout, 48 groups and gate/up and down '
        'matrix dimensions as the actual source. Three alternating iterations per layer. Max rank is taken separately for each '
        'observed phase and the measured sequential pair; separate phase maxima are never added. No actual model weights, '
        'activation function, scatter, combine, routing, migration or service throughput is measured.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.raw,a.out)
