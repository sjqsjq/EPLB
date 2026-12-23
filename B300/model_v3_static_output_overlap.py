"""Compare the actual static V3 output differences with existing native/online diagnostics."""
import argparse
import json
from pathlib import Path

from model_formal_arm_report import write_csv

SOURCES={'native':'v3-fixed-cohort-06/prover-identity','native_repeat':'v3-fixed-cohort-06/prover-repeat',
    'static':'v3-static-fit-no-replica-01/static','high_native':'v3-persistent-c256-chunk32768-01/native',
    'late_online':'v3-fixed-cohort-11/prover-aero','original_native_online':'v3-fixed-cohort-06/prover-aero'}


def report(root,out):
    private=(root/'private').resolve();data={key:[json.loads(line) for line in (private/source/'requests.jsonl').open()] for key,source in SOURCES.items()}
    base=data['native']
    if len(base)!=4096 or any(len(v)!=4096 or any('error' in b or (a['index'],a['input_sha256'],a['output_tokens'])!=(b['index'],b['input_sha256'],b['output_tokens']) for a,b in zip(base,v)) for v in data.values()):
        raise ValueError('Actual request identities or outputs differ in coverage')
    differences={k:{i for i,(a,b) in enumerate(zip(base,v)) if a['output_sha256']!=b['output_sha256']} for k,v in data.items()}
    if differences['native_repeat']:raise ValueError('Native reference controls differ')
    rows=[];positions=[];alternate=set()
    for name in ('high_native','late_online','original_native_online'):
        shared=differences['static']&differences[name]
        same={i for i in shared if data['static'][i]['output_sha256']==data[name][i]['output_sha256']};alternate|=same
        rows.append(dict(comparison=name,actual_static_differences=len(differences['static']),actual_comparison_differences=len(differences[name]),
            shared_difference_positions=len(shared),same_alternate_output_positions=len(same),static_only_positions=len(differences['static']-differences[name])))
    for i in sorted(differences['static']):
        positions.append(dict(index=i,**{f'{name}_same_alternate':data['static'][i]['output_sha256']==data[name][i]['output_sha256'] for name in ('high_native','late_online','original_native_online')}))
    rows.append(dict(comparison='union_same_alternate',actual_static_differences=len(differences['static']),actual_comparison_differences=None,
        shared_difference_positions=None,same_alternate_output_positions=len(alternate),static_only_positions=len(differences['static']-alternate)))
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'summary.csv',rows);write_csv(out/'positions.csv',positions)
    (out/'provenance.md').write_text('Rechecks all 4096 identical ordered request input hashes and output lengths across the actual '
        'native controls, frozen static V3, higher-prefill native control, and two previous native-combine online diagnostic arms. '
        'Counts exact alternate output equality among observed differences. Overlap establishes shared sensitive output positions only; '
        'it does not identify the numerical mechanism or validate the incorrect static or online arms. No raw inputs or output hashes exported.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();report(a.root,a.out)
