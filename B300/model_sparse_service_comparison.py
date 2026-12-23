"""Cross-model actual sparse fixed and single-domain service outcomes."""
import argparse
import csv
import json
from pathlib import Path

from model_formal_arm_report import write_csv


CASES=(('v3','08'),('glm53','07'),('v41flash','15'))


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compare(results,out):
    fixed=[]
    formal=[]
    for mid,session in CASES:
        source=results/f'{mid}-fixed-cohort-{session}'
        gate=json.loads((source/'gate.json').read_text())
        verify=table(source/'fixed-verification.csv')
        rank=table(source/'fixed-rank-evidence.csv')
        sparse=table(source/'sparse-layers.csv')
        if len(verify)!=3 or len(rank)!=8 or len(sparse)!=8:
            raise ValueError('Incomplete fixed cohort evidence')
        fixed.append(dict(model=mid,session=session,scope='fixed_cohort_diagnostic',passed=gate['passed'],
             expected_outputs=verify[0]['expected_outputs'],minimum_exact_outputs=min(int(x['exact_outputs']) for x in verify),
             expected_cohorts=verify[0]['expected_cohorts'],minimum_matched_cohorts=min(int(x['actual_matched_global_cohorts']) for x in verify),
             actual_samples=gate['route_samples'],actual_searches=gate['planner_searches'],actual_commits=gate['actual_commits'],
             actual_pairs=gate['actual_pairs'],staging_skips=gate['staging_skips'],
             byte_audited_tensors=sum(int(x['byte_audited_tensors']) for x in rank),
             common_sparse_layers=sparse[0]['common_sparse_layers'],source_result=source.name))
        for domain in ('prover','book'):
            path=results/f'{mid}-fixed-formal-{session}-{domain}-aero'
            if not (path/'summary.csv').is_file():
                # A missing formal arm is not an observed zero-throughput result.
                formal.append(dict(model=mid,session=session,domain=domain,scope='not_measured',completed='',exact_outputs='',
                    actual_samples='',actual_searches='',timed_commits='',timed_pairs='',observed_sparse_req_s='',
                    reference_role='',reference_req_s='',observed_pct_vs_reference='',native_identity_req_s='',
                    observed_pct_vs_native_identity='',native_repeat_req_s='',observed_pct_vs_native_repeat='',source_result=''))
                continue
            row=table(path/'summary.csv')[0]
            comparison={x['role']:x for x in table(path/'comparison.csv')}
            reference=comparison.get('original_reconstruction',comparison.get('original_native_aero'))
            native=comparison['native_identity']['observed_requests_per_s']
            repeat=comparison['native_repeat']['observed_requests_per_s']
            value=row['observed_requests_per_s']
            def pct(base):
                return 100*(float(value)/float(base)-1) if value and base else ''
            formal.append(dict(model=mid,session=session,domain=domain,scope=row['scope'],completed=row['actual_completed'],
                exact_outputs=row['exact_outputs'],actual_samples=row['actual_route_samples'],actual_searches=row['planner_searches'],
                timed_commits=row['definitely_timed_commits'],timed_pairs=row['definitely_timed_pairs'],observed_sparse_req_s=value,
                reference_role=reference['role'] if reference else '',reference_req_s=reference['observed_requests_per_s'] if reference else '',
                observed_pct_vs_reference=pct(reference['observed_requests_per_s']) if reference else '',native_identity_req_s=native,
                observed_pct_vs_native_identity=pct(native),native_repeat_req_s=repeat,observed_pct_vs_native_repeat=pct(repeat),
                source_result=path.name))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'fixed.csv',fixed)
    write_csv(out/'formal.csv',formal)
    (out/'provenance.md').write_text('Cross-model actual original-handle sparse continuation. Fixed diagnostics '
        'require matching global cohorts and per-rank migration/byte/map proof. Formal rows preserve the '
        'strict Identity output gate, native Repeat and earlier reference throughput; observed measurements '
        'can be diagnostic. Flash Prover earlier reference was the original native AERO, while its Book '
        'reference and V3/GLM references use original-rank reconstruction. The V3 Prover was not measured '
        'on this runtime after the actual Book CUDA startup failure. This supplements the existing four-model '
        'formal coverage aggregate and the separate Flash drained-dual report.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    compare(args.results,args.out)
