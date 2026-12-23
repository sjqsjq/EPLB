"""Export actual synthetic DeepEP configuration observations and paired timing medians."""
import argparse
import json
from pathlib import Path
from statistics import median

from model_formal_arm_report import write_csv
import run


def report(raw,out):
    out.mkdir(parents=True,exist_ok=False);rows=[];detail=[];validation=[]
    for path in sorted(raw.glob('*.json')):
        records=json.loads(path.read_text())
        if not isinstance(records,list):continue
        if {r['rank'] for r in records}!=set(range(8)):raise ValueError('Incomplete actual ranks')
        base=dict(pattern=records[0]['pattern'],nominal_rows=records[0]['nominal_rows'])
        for record in records:
            for mode,checks in record['checks'].items():validation.append(dict(**base,mode=mode,rank=record['rank'],actual_source_rows=record['actual_source_rows'],**checks))
            for measurement in record['measurements']:detail.append(dict(**base,rank=record['rank'],**measurement))
        for mode in records[0]['checks']:
            checks=[r['checks'][mode] for r in records];samples=[m for r in records for m in r['measurements'] if m['mode']==mode]
            entry=dict(**base,mode=mode,all_actual_outputs_exact=all(all(c[k] for k in c if k.endswith('_exact')) for c in checks),
                actual_timed_combines_exact=bool(samples) and all(m['combined_exact'] for m in samples),actual_timed_rank_samples=len(samples))
            for metric in ('dispatch_gpu_ms','combine_gpu_ms','total_gpu_ms','host_ms'):
                entry[metric+'_median_max_rank']=median([max(m[metric] for m in samples if m['iteration']==i) for i in range(5)]) if len(samples)==40 else None
            rows.append(entry)
    if rows:write_csv(out/'summary.csv',rows)
    if detail:write_csv(out/'timings.csv',detail)
    if validation:write_csv(out/'rank-evidence.csv',validation)
    if (raw/'manifest.json').exists():run.write(out/'manifest.json',run.read(raw/'manifest.json'))
    (out/'provenance.md').write_text('Actual eight-rank synthetic Flash-shaped BF16 DeepEP dispatch and native combine, '
        'same synthetic inputs within each case, no expert computation, no model routing trace or online migration. '
        'Default20, matched40, and the native SGLang SM100 (B200) 64-SM configuration are compared with nearly identical '
        'NVL buffer hints and common actual buffer allocation; this platform exposes SM10.3 so the SM100 auto-selection does not apply. '
        'Full dispatch results, local IDs/weights/aligned counts and combined BF16 elements are compared exactly. '
        'Alternating five timed observations, median of per-iteration max rank. This tests the communication path only; '
        'the 64-SM setting also changes chunk sizes, and no end-to-end performance or isolated SM-count effect is inferred.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.raw,a.out)
