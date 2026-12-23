"""Compare actual Flash sparse policy arms and independent fit/holdout layer-pool replay."""
import argparse
import csv
from pathlib import Path

from model_formal_arm_report import evidence, write_csv
import run


KEYS=('kv_tokens','dsv4_max_num_reqs','dsv4_full_logical_tokens','dsv4_swa_tokens',
      'dsv4_c4_tokens','dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state')


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def capacity(path, method):
    ranks,_=evidence(path,method)
    if len(ranks)!=8 or not all(r['dsv4_pool_events'] for r in ranks):
        return None
    return {r['rank']:tuple(r[k] for k in KEYS) for r in ranks}


def compare(root, results, out):
    private=(root/'private').resolve()
    replay=read(results/'multi-model-persistent-layer-pool-replay-01/replay.csv')
    rows=[]
    for domain in ('book','prover'):
        previous_rate=None
        for session,policy,cap in (('15','full_sparse',None),('16','per_window_eight',None),
                                   ('17','persistent_eight',8),('18','persistent_four',4)):
            source=results/f'v41flash-fixed-formal-{session}-{domain}-aero'
            if not (source/'summary.csv').is_file():
                continue
            row=read(source/'summary.csv')[0]
            refs={r['role']:r for r in read(source/'comparison.csv')}
            folder=private/f'v41flash-fixed-cohort-{session}'
            actual=capacity(folder/f'{domain}-aero','aero')
            repeat=capacity(folder/f'{domain}-repeat','identity')
            identity=capacity(folder/f'{domain}-identity','identity')
            hist=read(source/'active-layer-history.csv') if (source/'active-layer-history.csv').exists() else []
            if hist and any(r['verified']!='True' for r in hist):
                raise ValueError('Unverified published map history')
            if cap is not None:
                fit=next(r for r in replay if r['model']=='v41flash' and r['domain']==domain
                         and r['cap']==str(cap) and r['selection']=='shared_persistent_pool'
                         and r['partition']=='holdout')
            else:
                fit={}
            rate=float(row['observed_requests_per_s']) if row['observed_requests_per_s'] else None
            def pct(base):
                return 100*(rate/float(base)-1) if rate is not None and base else ''
            native_flags=run.read(folder/f'{domain}-identity/launch.json')['flags']
            repeat_flags=run.read(folder/f'{domain}-repeat/launch.json')['flags']
            native_rate=refs['native_identity']['observed_requests_per_s']
            repeat_rate=refs['native_repeat']['observed_requests_per_s']
            rows.append(dict(domain=domain,session=session,policy=policy,scope=row['scope'],
                 completed=row['actual_completed'],exact_to_identity=row['exact_outputs'],
                 actual_samples=row['actual_route_samples'],actual_searches=row['planner_searches'],
                 timed_commits=row['definitely_timed_commits'],timed_pairs=row['definitely_timed_pairs'],
                 actual_verified_publications=len(hist) if hist else '',
                 minimum_actual_active_layers=min(int(r['active_layers']) for r in hist) if hist else '',
                 maximum_actual_active_layers=max(int(r['active_layers']) for r in hist) if hist else '',
                 last_actual_cross_rank_slots=hist[-1]['cross_rank_slots'] if hist else '',
                 observed_requests_per_s=rate,previous_policy_observed_requests_per_s=previous_rate,
                 observed_pct_vs_previous=pct(previous_rate),native_identity_req_s=native_rate,native_identity_canonical=native_flags.get('AERO_CANONICAL_MOE_SUM'),
                 native_identity_original_rank=native_flags.get('AERO_NATIVE_RANK_REDUCE'),
                 observed_pct_vs_identity=pct(native_rate),same_identity_pool=actual is not None and actual==identity,
                 native_repeat_req_s=repeat_rate,native_repeat_canonical=repeat_flags.get('AERO_CANONICAL_MOE_SUM'),
                 native_repeat_original_rank=repeat_flags.get('AERO_NATIVE_RANK_REDUCE'),observed_pct_vs_repeat=pct(repeat_rate),
                 same_repeat_pool=actual is not None and actual==repeat,
                 holdout_peak_reduction_proxy_pct=fit.get('peak_reduction_pct',''),
                 holdout_simulated_worst_ratio=fit.get('simulated_worst_ratio',''),source_result=source.name))
            previous_rate=rate
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'comparison.csv',rows)
    (out/'provenance.md').write_text('Actual independently measured single-domain Flash service policy arms. '
         'Same native Repeat capacity is recomputed from eight rank allocation records. Native Identity and Repeat use distinct canonical and original-rank configurations shown in separate columns. '
         'Live active layer counts are available only for candidates with published mapping snapshots; earlier '
         'first-hit logs or cumulative planned layers cannot establish current active counts. The frozen common '
         'pool holdout rows are offline raw-token peak proxies from independent calibration, distinct from '
         'measured service throughput. The four-layer Prover row is included only if the newly authorized cross-domain arm was actually measured. Strict correctness and timed '
         'migration scope are retained even if observed throughput is favorable.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    compare(args.root,args.results,args.out)
