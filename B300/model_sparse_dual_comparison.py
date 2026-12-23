"""Summarize the measured Flash drained dual arms, retaining strict output failures."""
import argparse
import csv
from pathlib import Path

from model_formal_arm_report import write_csv


METHODS=('identity','repeat','aero','static','eplb')


def compare(results,out):
    rows=[]
    phases=[]
    for method in METHODS:
        path=results/f'v41flash-sparse-dual-15-{method}'
        if not (path/'summary.csv').is_file():
            raise FileNotFoundError(f'Actual report missing for {method}')
        with (path/'summary.csv').open() as fp:
            records=list(csv.DictReader(fp))
        if len(records)!=1 or records[0]['method']!=method:
            raise ValueError(f'Unexpected report for {method}')
        row=dict(records[0],source_result=path.name)
        rows.append(row)
        if (path/'phases.csv').is_file():
            with (path/'phases.csv').open() as fp:
                phases.extend(dict(method=method,scope=row['scope'],**p) for p in csv.DictReader(fp))
    refs={row['method']:float(row['observed_requests_per_s']) for row in rows[:2]}
    for row in rows:
        value=row['observed_requests_per_s']
        for method,base in refs.items():
            row[f'observed_vs_{method}_pct']=100*(float(value)/base-1) if value else ''
        row['strict_same_pool_online_vs_identity_pct']=(row['observed_vs_identity_pct']
            if row['scope']=='validated_online' and row['capacity_matches_native']=='True' else '')
        row['strict_same_pool_online_vs_repeat_pct']=(row['observed_vs_repeat_pct']
            if row['scope']=='validated_online' and row['capacity_matches_repeat']=='True' else '')
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'summary.csv',rows)
    write_csv(out/'phases.csv',phases)
    (out/'provenance.md').write_text('Observed actual drained 4096 Prover then 4096 Book, one continuous service '
        'per separate arm, C128 EP8. Source reports independently check ordered output hashes, serial probes, '
        'global capacity and actual transactions. Observed performance percentages are preserved even for '
        'diagnostic arms; strict same-pool online percentages require the validated AERO gate. Both exact native '
        'references are included because measured native throughput itself varies across separate launches. '
        'Static uses 1024 disjoint independent native calibration requests; dynamic requires actual all-rank '
        'native rebalance in the measured interval. See per-arm provenance and capacity records.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    compare(args.results,args.out)
