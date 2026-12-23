"""Compare V3 cached sparse formal outputs with both native replicas and the original reconstruction."""
import argparse
import json
from pathlib import Path

import client
from model_commit_progress import commit_bounds
from model_formal_arm_report import write_csv
import run


def report(root, domain, out):
    folder=(root/'private').resolve()/'v3-fixed-cohort-09'
    prior=folder.parent/'v3-fixed-cohort-03'
    paths=[folder/f'{domain}-identity',folder/f'{domain}-repeat',prior/f'{domain}-aero',folder/f'{domain}-aero']
    records=[[json.loads(line) for line in (p/'requests.jsonl').open()] for p in paths]
    if any(len(rs)!=4096 or any('error' in r for r in rs) for rs in records):
        raise ValueError('Incomplete formal V3 records')
    for i,row in enumerate(zip(*records)):
        if {r['index'] for r in row}!={i} or len({r['input_sha256'] for r in row})!=1:
            raise ValueError('Formal ordered inputs differ')
    summary=run.read(paths[-1]/'summary.json')
    commits=commit_bounds(paths[-1]/'server.log',summary['start_unix_ns']/1e9)
    timed=[c for c in commits if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
    if not timed:
        raise ValueError('Missing definitely timed true V3 commit')
    strata=[]
    positions=[]
    for name,begin,end in (('first_C128',0,128),('middle',128,3968),('last_C128',3968,4096)):
        counts=dict(domain=domain,stratum=name,requests=end-begin,native_repeat_mismatches=0,
                    sparse_identity_mismatches=0,sparse_repeat_mismatches=0,sparse_original_mismatches=0,
                    sparse_new_when_native_pair_exact=0)
        for i in range(begin,end):
            native,repeat,old,actual=[rs[i] for rs in records]
            a,b,c,d=[r['output_sha256'] for r in (native,repeat,old,actual)]
            counts['native_repeat_mismatches']+=a!=b
            counts['sparse_identity_mismatches']+=a!=d
            counts['sparse_repeat_mismatches']+=b!=d
            counts['sparse_original_mismatches']+=c!=d
            counts['sparse_new_when_native_pair_exact']+=a==b and a!=d
            if not a==b==c==d:
                positions.append(dict(index=i,stratum=name,native_pair_exact=a==b,sparse_identity_exact=a==d,
                     sparse_repeat_exact=b==d,sparse_original_exact=c==d,start_s=actual['start_s'],
                     completion_s=actual['end_s'],first_timed_commit_lower_s=timed[0][3],
                     last_timed_commit_upper_s=timed[-1][4],
                     completed_before_first_timed_commit=actual['end_s']<timed[0][3],
                     sent_after_last_timed_commit=actual['start_s']>timed[-1][4]))
        strata.append(counts)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'distribution.csv',strata)
    write_csv(out/'positions.csv',positions)
    rows=[dict(role=role,exact_to_identity=round(client.agreement(rs,records[0])*4096),
               exact_to_repeat=round(client.agreement(rs,records[1])*4096),
               exact_to_sparse=round(client.agreement(rs,records[3])*4096))
          for role,rs in zip(('native_identity','native_repeat','original_reconstruction','cached_sparse'),records)]
    write_csv(out/'agreement.csv',rows)
    (out/'provenance.md').write_text('Actual ordered formal V3 client records, two native controls, original '
        'reconstruction and cached sparse candidate. Frozen first/middle/last client index strata are distinct '
        'from global GPU forward membership. Commit-relative times use conservative one-second log timestamp bounds '
        'for definitely timed migrations; startup commits may precede measurement. No output or input hashes exported. '
        'Any departure from the exact native reference remains a strict diagnostic.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--domain',choices=('book','prover'),required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    report(args.root,args.domain,args.out)
