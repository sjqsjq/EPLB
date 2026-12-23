"""Export all actual native versus reconstructed handle comparisons, including failed fields."""
import argparse
import json
from pathlib import Path
from statistics import median

from model_formal_arm_report import write_csv
import run


def report(raw,out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[];case_rows=[];timings=[]
    for path in sorted(raw.glob('*.json')):
        records=json.loads(path.read_text())
        if not isinstance(records,list):continue
        if {r['rank'] for r in records}!=set(range(8)):raise ValueError('Incomplete actual eight-rank comparison')
        base=dict(pattern=records[0]['pattern'],nominal_rows=records[0]['nominal_rows'])
        for record in records:
            row=dict(**base,rank=record['rank'],source_rows=record['source_rows'],actual_receive_rows=record['actual_receive_rows'],
                combined_mismatches=record['combined_mismatches'],timed_handle_mismatch=record.get('timed_handle_mismatch',False))
            for field,native,known in zip(('rank_prefix','send_channel_prefix','recv_channel_prefix','source_indices','rank_mask','send_head'),record['actual_exact_native_fields'],record['actual_known_count_exact_fields']):
                row[field+'_exact']=native;row[field+'_known_exact']=known
            rows.append(row)
            for timing in record['measurements']:timings.append(dict(**base,rank=record['rank'],**timing))
        exact=all(all(r['actual_exact_native_fields']+r['actual_known_count_exact_fields']) for r in records)
        values=dict(**base,actual_all_fields_exact=exact,actual_combined_mismatches=sum(r['combined_mismatches'] for r in records) if all(r['combined_mismatches'] is not None for r in records) else None,
            timed_all_fields_exact=all(not r.get('timed_handle_mismatch') and len(r['measurements'])==15 for r in records))
        if all(len(r['measurements'])==15 for r in records):
            for mode in ('native','constructed','constructed_known'):
                for metric in ('gpu_ms','host_ms'):
                    samples=[max(t[metric] for r in records for t in r['measurements'] if t['mode']==mode and t['iteration']==i) for i in range(5)]
                    values[f'{mode}_median_max_rank_{metric}']=median(samples)
        case_rows.append(values)
    if rows:write_csv(out/'rank-evidence.csv',rows)
    if timings:write_csv(out/'timings.csv',timings)
    if case_rows:
        fields=sorted({key for row in case_rows for key in row});write_csv(out/'summary.csv',[{key:row.get(key) for key in fields} for row in case_rows])
    if (raw/'manifest.json').exists():run.write(out/'manifest.json',run.read(raw/'manifest.json'))
    (out/'provenance.md').write_text('Actual synthetic eight-rank DeepEP 1.2.1 intranode metadata comparison. '
        'The native dummy dispatch uses actual rank/expert layout. Constructed handles exchange exact logical rank membership '
        'and derive prefix/channel/source indices and send-head tensors from the locally installed implementation. '
        'All six fields must match native on all ranks before calling native combine; combined BF16 outputs are compared elementwise. '
        'Timing measures only handle construction, alternating three methods, median of maximum rank per iteration. '
        'The known-count mode receives synthetic source sizes provided by the test; a serving integration must independently validate its actual global geometry. '
        'This is a synthetic communication metadata test with no model loading, online migration or service performance claim.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.raw,a.out)
