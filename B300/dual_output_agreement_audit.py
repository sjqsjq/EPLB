"""Inspect exact output disagreement overlap in completed diagnostic arms."""
import argparse
import csv
import json
from pathlib import Path

COUNT = 2048
ARMS = ('identity','repeat','aero')
SESSIONS = (
    ('v3','virtual'), ('v3','native-rank'),
    ('v41flash','canonical'), ('v41flash','virtual'),
    ('glm53','canonical'), ('glm53','virtual'),
)


def arm_path(folder, model, arm):
    return folder / 'runs' / f'pilot-prover_book-01-{arm}' if model=='v3' else folder / arm


def read(path):
    if not (path/'done.json').is_file():
        raise ValueError('Incomplete actual arm')
    summary = json.loads((path/'summary.json').read_text())
    if summary['completed'] != COUNT or summary['errors']:
        raise ValueError('Arm has incomplete or failed requests')
    records = {}
    with (path/'requests.jsonl').open() as fp:
        for record in map(json.loads,fp):
            index = record['index']
            if 'error' in record or index in records or not record.get('output_sha256'):
                raise ValueError('Invalid actual request row')
            records[index] = (record['input_sha256'],record['output_sha256'])
    if set(records) != set(range(COUNT)):
        raise ValueError('Unexpected ordered input index range')
    return records


def disagreement(a,b,indices):
    return {index for index in indices if a[index][1] != b[index][1]}


def report(private,out):
    rows=[]
    for model,reduction in SESSIONS:
        folder=private/f'{model}-dual-{reduction}-audit-01'
        native=read(arm_path(private/f'{model}-dual-canonical-native-01',model,'identity'))
        identity,repeat,aero=(read(arm_path(folder,model,arm)) for arm in ARMS)
        if any(any(r[i][0]!=native[i][0] for i in range(COUNT)) for r in (identity,repeat,aero)):
            raise ValueError('Frozen input order differs')
        for scope,indices in (('full',range(COUNT)),('prover',range(1024)),('book',range(1024,COUNT))):
            r=disagreement(repeat,identity,indices);a=disagreement(aero,identity,indices)
            ra=disagreement(repeat,aero,indices)
            ni,nr,na=(disagreement(arm,native,indices) for arm in (identity,repeat,aero))
            rows.append(dict(model=model,reduction=reduction,scope=scope,requests=len(indices),
                             repeat_identity_mismatches=len(r),aero_identity_mismatches=len(a),
                             repeat_aero_mismatches=len(ra),both_differ_from_identity=len(r&a),
                             both_differ_from_identity_same_output=len((r&a)-ra),
                             repeat_only_differs_from_identity=len(r-a),aero_only_differs_from_identity=len(a-r),
                             identity_native_mismatches=len(ni),repeat_native_mismatches=len(nr),aero_native_mismatches=len(na),
                             all_three_differ_from_native=len(ni&nr&na),
                             all_three_differ_from_native_same_output=len((ni&nr&na)-(r|a)),
                             aero_only_differs_from_native=len(na-(ni|nr))))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'summary.csv').open('x',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (out/'provenance.md').write_text('Six completed, independently audited diagnostic groups with actual native reference, each using the same frozen 2048 input stream within its model. All four arms per group have complete successful request records and identical input hash at every index. This CPU report counts exact output-hash disagreements and their overlap, including direct repeat/AERO agreement that is not visible in the original Identity-relative fractions. Per-domain counts split the original frozen Prover and Book halves. Differences are descriptive; agreement between the AERO arm and the independent same-backend repeat does not establish native equivalence or isolate numerical or scheduling causes. Existing formal gates remain unchanged and none of these groups is a validated timed comparison. The earlier V3 canonical startup failure has no completed three-arm stream and remains separately archived. No raw request content, input/output hash, token or request identifier is exported.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('private',type=Path);parser.add_argument('out',type=Path);args=parser.parse_args()
    report(args.private,args.out)
