"""Aggregate actual Qwen saved-tensor cohorts without pooling technical repeats as requests."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import numpy as np

COHORTS = (("prover1024", "q235-local081-matched-01", "q235-local081-prefix-01"),
           ("book1024", "q235-local081-book1024-matched-01", "q235-local081-book1024-prefix-01"),
           ("prover4096", "q235-local081-prover4096-full-matched-01", "q235-local081-prover4096-full-prefix-01"),
           ("book4096", "q235-local081-book4096-matched-01", "q235-local081-book4096-prefix-01"))


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def write(path, rows):
    if rows:
        with path.open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def request_interval(cohort,metric,values):
    values=np.asarray(values,dtype=float)
    samples=np.random.default_rng(20261223).choice(values,(10000,len(values)),replace=True).mean(axis=1)
    low,high=np.quantile(samples,[0.025,0.975])
    return dict(cohort=cohort,metric=metric,n_independent_requests=len(values),mean_us=float(values.mean()),
                bootstrap_percentile_low_us=float(low),bootstrap_percentile_high_us=float(high),
                positive_requests=int((values>0).sum()),negative_requests=int((values<0).sum()),zero_requests=int((values==0).sum()))


def summarize(results,out):
    out.mkdir(exist_ok=True,parents=True)
    stages=[];matched=[];contrasts=[];support=[];full_requests=[];full_summary=[];correctness=[];failures=[];captures=[];uncertainty=[]
    for cohort,matched_name,prefix_name in COHORTS:
        for name in (matched_name,prefix_name):
            folder=results/name;path=folder/'summary.json'
            if not path.exists():continue
            summary=json.loads(path.read_text());check=summary.get('client_check',{})
            stages.append(dict(cohort=cohort,stage=name,complete=summary.get('actual_complete'),expected_pairs=summary.get('expected_pairs'),
                               verified_pairs=summary.get('verified_pairs'),technical_repeats=summary.get('actual_pair_repetitions'),
                               restored_layer_inputs=summary.get('restored_layer_inputs'),trigger_requests=check.get('completed'),
                               trigger_exact_to_reference=check.get('matching_reference'),plan_sha=summary.get('plan_sha')))
            if not summary.get('actual_complete'):continue
            pair_rows=read(folder/'pair-summary.csv')
            correctness.append(dict(cohort=cohort,stage=name,verified_pairs=summary['verified_pairs'],restored_layer_inputs=summary['restored_layer_inputs'],
                max_same_layout_differing=max(max(int(r['max_before_same_layout_differing']),int(r['max_after_same_layout_differing'])) for r in pair_rows),
                max_cross_layout_relative_l2=max(max(float(r['max_before_rel_l2']),float(r['max_after_rel_l2'])) for r in pair_rows),
                trigger_exact_to_reference=check['matching_reference'],trigger_requests=check['completed']))
            if name==matched_name:
                identity=next(r for r in read(folder/'identity-peak-range.csv') if r['layer']=='all')
                measured=read(folder/'matched-measurements.csv')
                keys={}
                for row in measured:keys.setdefault((row['layer'],row['sample']),set()).add(row['background'])
                common={key for key,backgrounds in keys.items() if backgrounds=={'near','mid','high'}}
                for row in read(folder/'matched-summary.csv'):
                    if row['scope']!='common_three_backgrounds':continue
                    pool=[float(r['before_peak_mean']) for r in measured if r['background']==row['background'] and (r['layer'],r['sample']) in common]
                    matched.append(dict(cohort=cohort,**row,identity_min_peak_mean=identity['min_padded_peak_mean'],identity_max_peak_mean=identity['max_padded_peak_mean'],
                                        constructed_min_peak_mean=min(pool),constructed_max_peak_mean=max(pool)))
                contrasts.extend(dict(cohort=cohort,**r) for r in read(folder/'background-contrast-summary.csv'))
                requests=[r for r in read(folder/'request-background-contrasts.csv') if r['all_four_layers']=='True']
                for contrast in ('mid_minus_near','high_minus_near'):
                    pool=[r for r in requests if r['contrast']==contrast]
                    if pool:
                        for timing in ('wall','cuda'):
                            uncertainty.append(request_interval(cohort,f'{contrast}_{timing}',[float(r[f'mean_layer_{timing}_difference_us']) for r in pool]))
            else:
                support.extend(dict(cohort=cohort,**r) for r in read(folder/'prefix-common-support.csv'))
                rows=[r for r in read(folder/'prefix-full-by-input.csv') if r['actual_valid']=='True']
                for sample in sorted({int(r['sample']) for r in rows}):
                    pool=[r for r in rows if int(r['sample'])==sample];wall=[float(r['direct_wall_saving_us']) for r in pool]
                    full_requests.append(dict(cohort=cohort,sample=sample,layer_inputs=len(pool),timed_layer_inputs=sum(int(r['step'])>0 for r in pool),
                                              zero_step_layer_inputs=sum(int(r['step'])==0 for r in pool),all_four_layers=len(pool)==4,
                                              mean_layer_direct_wall_saving_us=statistics.mean(wall),sum_four_layer_direct_wall_saving_us=sum(wall)))
                complete_requests=[r for r in full_requests if r['cohort']==cohort and r['all_four_layers']]
                timed=[float(r['direct_wall_saving_us']) for r in rows if int(r['step'])>0]
                if complete_requests:
                    uncertainty.append(request_interval(cohort,'full_prefix_mean_layer_wall',[r['mean_layer_direct_wall_saving_us'] for r in complete_requests]))
                    full_summary.append(dict(cohort=cohort,n_independent_requests=len(complete_requests),n_layer_inputs=len(rows),n_timed_layer_inputs=len(timed),
                        n_zero_step_layer_inputs=len(rows)-len(timed),mean_request_layer_direct_wall_saving_us=statistics.mean(r['mean_layer_direct_wall_saving_us'] for r in complete_requests),
                        median_request_layer_direct_wall_saving_us=statistics.median(r['mean_layer_direct_wall_saving_us'] for r in complete_requests),
                        mean_request_sum_of_four_layer_direct_savings_us=statistics.mean(r['sum_four_layer_direct_wall_saving_us'] for r in complete_requests),
                        mean_timed_layer_direct_wall_saving_us=statistics.mean(timed) if timed else None,
                        positive_timed_layers=sum(v>0 for v in timed),negative_timed_layers=sum(v<0 for v in timed),zero_timed_layers=sum(v==0 for v in timed)))
    old=results/'q235-local081-matched-01'
    if (old/'summary.json').exists() and (old/'manifest.json').exists():
        s=json.loads((old/'summary.json').read_text());manifest=json.loads((old/'manifest.json').read_text())
        if manifest.get('captured_rank_file_digests_verified') and s.get('restored_layer_inputs')==48:
            captures.append(dict(stage=manifest['source_capture'],cohort='prover1024',input_tokens=1024,actual_rank_files=384,
                actual_layer_inputs=48,capture_complete=True,plan_ready=True,plan_sha=s['plan_sha']))
    for folder in sorted(results.glob('q235-local081-*-capture-01')):
        path=folder/'summary.json'
        if path.exists():
            s=json.loads(path.read_text())
            captures.append(dict(stage=folder.name,cohort=s.get('cohort'),input_tokens=s.get('input_tokens'),actual_rank_files=s.get('actual_rank_files'),
                actual_layer_inputs=s.get('actual_layer_inputs'),capture_complete=s.get('actual_capture_complete'),plan_ready=s.get('plan_ready'),plan_sha=s.get('plan_sha')))
            if not s.get('actual_complete'):
                failures.append(dict(stage=folder.name,actual_rank_files=s.get('actual_rank_files'),actual_layer_inputs=s.get('actual_layer_inputs'),
                                     capture_complete=s.get('actual_capture_complete'),plan_ready=s.get('plan_ready'),reason=s.get('reason')))
    for name,rows in (('stages.csv',stages),('captures.csv',captures),('matched.csv',matched),('background-contrasts.csv',contrasts),('prefix-common-support.csv',support),
                      ('prefix-full-by-request.csv',full_requests),('prefix-full-summary.csv',full_summary),('layer-correctness.csv',correctness),('failed-captures.csv',failures),('request-uncertainty.csv',uncertainty)):
        write(out/name,rows)
    (out/'provenance.md').write_text('Actual Qwen saved-layer diagnostic replay across the Prover/Book 1024 and 4096 cohorts, EP8. Each matched comparison has a fixed one-block net transfer and exact peak decrease. The six background orders are counterbalanced by request. Technical repeats are summarized within a pair before within-input/layer contrasts; four layers are aggregated per original request. Descriptive percentile bootstrap intervals use 10,000 resamples of the original request-level values with seed 20261223, separately per cohort and metric. Prefix comparisons retain fixed common support by depth and Full per input. Zero-step Full is a planner stop with defined zero change, separate from a measured timed contrast. Wall and CUDA savings are layer diagnostic measurements; service throughput and production migration costs are separate archives. Failed captures retained.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=Path('B300/results'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();summarize(a.results,a.out)
