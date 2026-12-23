"""Audit actual GLM persistent candidate output agreement with both native and prior sparse arms."""
import argparse
import json
from pathlib import Path

import client
from model_commit_progress import commit_bounds
from model_formal_arm_report import write_csv
import run


def report(root,domain,out):
    private=(root/'private').resolve();folder=private/'glm53-fixed-cohort-09';prior=private/'glm53-fixed-cohort-08'
    paths=(folder/f'{domain}-identity',folder/f'{domain}-repeat',prior/f'{domain}-aero',folder/f'{domain}-aero')
    records=[[json.loads(line) for line in (p/'requests.jsonl').open()] for p in paths]
    if any(len(rows)!=4096 or any('error' in r for r in rows) for rows in records):
        raise ValueError('Incomplete formal records')
    summary=run.read(paths[-1]/'summary.json')
    commits=commit_bounds(paths[-1]/'server.log',summary['start_unix_ns']/1e9)
    timed=[c for c in commits if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
    if not timed:
        raise ValueError('Missing actual timed commits')
    rows=[]
    for i,(identity,repeat,old,actual) in enumerate(zip(*records)):
        if len({r['input_sha256'] for r in (identity,repeat,old,actual)})!=1 or any(r['index']!=i for r in (identity,repeat,old,actual)):
            raise ValueError('Ordered inputs differ')
        a,b,c,d=[r['output_sha256'] for r in (identity,repeat,old,actual)]
        if not a==b==c==d:
            rows.append(dict(index=i,stratum='first_C128' if i<128 else 'last_C128' if i>=3968 else 'middle',
                native_pair_exact=a==b,persistent_exact_identity=a==d,persistent_exact_repeat=b==d,
                persistent_exact_prior=c==d,start_s=actual['start_s'],completion_s=actual['end_s'],
                before_first_timed_commit=actual['end_s']<timed[0][3],after_last_timed_commit=actual['start_s']>timed[-1][4]))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'positions.csv',rows)
    roles=('native_identity','native_repeat','prior_bounded_sparse','persistent_sparse')
    write_csv(out/'agreement.csv',[dict(role=role,exact_to_identity=round(4096*client.agreement(rs,records[0])),
                 exact_to_repeat=round(4096*client.agreement(rs,records[1])),exact_to_persistent=round(4096*client.agreement(rs,records[3])))
                 for role,rs in zip(roles,records)])
    run.write(out/'summary.json',dict(candidate_new_differences_when_native_pair_exact=sum(r['native_pair_exact'] and not r['persistent_exact_identity'] for r in rows),
              candidate_differences_vs_prior=sum(not r['persistent_exact_prior'] for r in rows),
              exact_to_identity=sum(1 for a,b in zip(records[0],records[3]) if a['output_sha256']==b['output_sha256']),
              exact_to_repeat=sum(1 for a,b in zip(records[1],records[3]) if a['output_sha256']==b['output_sha256'])))
    (out/'provenance.md').write_text('Actual GLM 4096 ordered formal requests, native Identity canonical=0/original-rank=0, '
        'native Repeat canonical=1/original-rank=1, earlier bounded sparse candidate and persistent eight-layer candidate. '
        'The strict Identity output gate remains in force. All timing bounds refer to actual conservative all-rank commits. Input and output hashes remain private.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--domain',choices=('book','prover'),required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root,a.domain,a.out)
