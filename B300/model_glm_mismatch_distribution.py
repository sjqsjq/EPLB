"""Ordered client-strata analysis of GLM original/native/sparse output differences."""
import argparse
import json
from pathlib import Path

import run
from model_commit_progress import commit_bounds
from model_formal_arm_report import write_csv


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').open()]


def report(root,out):
    private=(root/'private').resolve()
    sparse=private/'glm53-fixed-cohort-07'
    prior=private/'glm53-fixed-cohort-04'
    distributions=[]
    positions=[]
    for domain in ('prover','book'):
        native,repeat,old,actual=[records(p) for p in (sparse/f'{domain}-identity',sparse/f'{domain}-repeat',
                              prior/f'{domain}-aero',sparse/f'{domain}-aero')]
        if any(len(rs)!=4096 for rs in (native,repeat,old,actual)):
            raise ValueError('Incomplete actual formal records')
        summary=run.read(sparse/f'{domain}-aero/summary.json')
        commits=commit_bounds(sparse/f'{domain}-aero/server.log',summary['start_unix_ns']/1e9)
        timed=[c for c in commits if c[3] is not None and c[3]>=0 and c[4]<=summary['duration_s']]
        if not timed:
            raise ValueError('No actual timed sparse commit')
        first_lower,first_upper=timed[0][3:5]
        last_upper=timed[-1][4]
        for label,begin,end in (('first_C128',0,128),('middle',128,3968),('last_C128',3968,4096)):
            counts=dict(domain=domain,client_index_stratum=label,requests=end-begin,repeat_vs_identity=0,
                        original_reconstruction_vs_identity=0,sparse_vs_identity=0,sparse_new_vs_exact_native_pair=0,
                        sparse_matches_repeat=0,sparse_matches_original_reconstruction=0)
            for i in range(begin,end):
                a,b,c,d=native[i],repeat[i],old[i],actual[i]
                if any(r.get('error') for r in (a,b,c,d)) or len({r['index'] for r in (a,b,c,d)})!=1 or len({r['input_sha256'] for r in (a,b,c,d)})!=1:
                    raise ValueError('Actual ordered request identity differs')
                rb=b['output_sha256']==a['output_sha256'];rc=c['output_sha256']==a['output_sha256'];rd=d['output_sha256']==a['output_sha256']
                dr=d['output_sha256']==b['output_sha256'];dc=d['output_sha256']==c['output_sha256']
                counts['repeat_vs_identity']+=int(not rb)
                counts['original_reconstruction_vs_identity']+=int(not rc)
                counts['sparse_vs_identity']+=int(not rd)
                counts['sparse_new_vs_exact_native_pair']+=int(rb and not rd)
                counts['sparse_matches_repeat']+=int(dr)
                counts['sparse_matches_original_reconstruction']+=int(dc)
                if not (rb and rc and rd):
                    positions.append(dict(domain=domain,index=i,client_index_stratum=label,
                        repeat_exact_identity=rb,original_reconstruction_exact_identity=rc,sparse_exact_identity=rd,
                        sparse_exact_repeat=dr,sparse_exact_original_reconstruction=dc,
                        sparse_start_s=d['start_s'],sparse_end_s=d['end_s'],first_commit_lower_s=first_lower,
                        first_commit_upper_s=first_upper,last_commit_upper_s=last_upper,
                        sparse_completed_before_first_commit=d['end_s']<first_lower,
                        sparse_sent_after_last_commit=d['start_s']>last_upper,
                        seconds_sent_after_last_commit_upper=max(0,d['start_s']-last_upper)))
            distributions.append(counts)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'distribution.csv',distributions)
    write_csv(out/'positions.csv',positions)
    (out/'provenance.md').write_text('Actual formal GLM C128 4096 ordered requests from preserved Identity, '
        'unmigrated Repeat, original-rank reconstruction and sparse original-handle arms in each domain. '
        'Strata use ordered client indices 0–127, 128–3967 and 3968–4095; these are first/last client '
        'concurrency-sized submission groups. Fixed global GPU forward membership is recorded separately '
        'in the fixed-cohort diagnostics. No input/output hashes are exported. Commit-relative times '
        'use conservative one-second log timestamp bounds. Original strict Identity gate is preserved.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    report(args.root,args.out)
