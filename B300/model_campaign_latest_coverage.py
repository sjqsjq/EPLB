"""Cross-model actual paired paper evidence at the current experiment checkpoint."""
import argparse
import csv
import json
from pathlib import Path

import client
from model_formal_arm_report import evidence,write_csv

CASES=(('v3','prover','10'),('v3','book','09'),('glm53','prover','09'),('glm53','book','09'),
       ('v41flash','prover','20'),('v41flash','book','18'))
NAMES={'v3':'DeepSeek-V3','glm53':'GLM-5.3','v41flash':'DeepSeek-V4.1-Flash'}


def table(path):
    with path.open() as f:return list(csv.DictReader(f))


def records(path):return [json.loads(line) for line in (path/'requests.jsonl').open()]


def pool(path,mid,method):
    ranks,_=evidence(path,method)
    keys=('kv_tokens',) if mid!='v41flash' else ('dsv4_max_num_reqs','dsv4_full_logical_tokens','dsv4_swa_tokens',
          'dsv4_c4_tokens','dsv4_c128_tokens','dsv4_c4_state','dsv4_c128_state')
    return {r['rank']:tuple(r[k] for k in keys) for r in ranks} if len(ranks)==8 else None


def row(native_rate,rate):return 100*(rate/native_rate-1)


def report(root,results,out):
    private=(root/'private').resolve();rows=[]
    for previous in table(results/'multi-model-formal-coverage-01/summary.csv'):
        if not previous['model'].startswith('Qwen'):continue
        rows.append(dict(model=previous['model'],domain=previous['domain'],concurrency=previous['concurrency'],
             scope=previous['scope'],completed=previous['requests'],exact_to_identity=previous['exact_native_outputs'],
             exact_to_other_native='',native_identity_req_s=previous['native_req_s'],native_other_req_s='',
             actual_aero_req_s=previous['aero_observed_req_s'],pct_vs_identity=previous['aero_observed_pct_vs_native'],
             pct_vs_other_native='',same_identity_pool=previous['capacity_same'],same_other_native_pool='',
             definitely_timed_commits=previous['definitely_timed_commit_count'],definitely_timed_pairs=previous['definitely_timed_pairs'],
             native_identity_canonical='',native_identity_original_rank='',native_other_canonical='',native_other_original_rank='',
             same_capacity_native_diagnostic_req_s='',pct_vs_same_capacity_native_diagnostic='',source=previous['source']))
    for mid,domain,session in CASES:
        folder=private/f'{mid}-fixed-cohort-{session}';source=results/f'{mid}-fixed-formal-{session}-{domain}-aero'
        arm=folder/f'{domain}-aero';identity=folder/f'{domain}-identity';repeat=folder/f'{domain}-repeat'
        s=table(source/'summary.csv')[0];actual=records(arm);ref=records(identity);other=records(repeat)
        if len(actual)!=4096 or any('error' in r for r in actual):raise ValueError('Selected arm is incomplete')
        exact=round(4096*client.agreement(actual,ref));exact_other=round(4096*client.agreement(actual,other))
        if exact!=int(s['exact_outputs']):raise ValueError('Prior exported exact count differs')
        rate=float(s['observed_requests_per_s']);native_rate=json.loads((identity/'summary.json').read_text())['requests_per_s'];other_rate=json.loads((repeat/'summary.json').read_text())['requests_per_s']
        f1=json.loads((identity/'launch.json').read_text())['flags'];f2=json.loads((repeat/'launch.json').read_text())['flags']
        actual_pool=pool(arm,mid,'aero');same=actual_pool is not None and actual_pool==pool(identity,mid,'identity');same_other=actual_pool is not None and actual_pool==pool(repeat,mid,'identity')
        ctl_rate='';ctl_pct=''
        if mid=='v3' and session=='10':
            control=folder/'prover-matched-native'
            if (control/'summary.json').is_file():
                ctl_rate=json.loads((control/'summary.json').read_text())['requests_per_s'];ctl_pct=row(ctl_rate,rate)
        rows.append(dict(model=NAMES[mid],domain=domain,concurrency=128,scope=s['scope'],completed=s['actual_completed'],
             exact_to_identity=exact,exact_to_other_native=exact_other,native_identity_req_s=native_rate,native_other_req_s=other_rate,
             actual_aero_req_s=rate,pct_vs_identity=row(native_rate,rate),pct_vs_other_native=row(other_rate,rate),
             same_identity_pool=same,same_other_native_pool=same_other,definitely_timed_commits=s['definitely_timed_commits'],
             definitely_timed_pairs=s['definitely_timed_pairs'],native_identity_canonical=f1.get('AERO_CANONICAL_MOE_SUM'),
             native_identity_original_rank=f1.get('AERO_NATIVE_RANK_REDUCE'),native_other_canonical=f2.get('AERO_CANONICAL_MOE_SUM'),
             native_other_original_rank=f2.get('AERO_NATIVE_RANK_REDUCE'),same_capacity_native_diagnostic_req_s=ctl_rate,
             pct_vs_same_capacity_native_diagnostic=ctl_pct,source=source.name))
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'coverage.csv',rows)
    (out/'provenance.md').write_text('Current four-model two-domain campaign checkpoint, retaining original Qwen '
         'verified actual C256 runs and selected newer measured actual C128 AERO variants for V3, GLM and Flash. '
         'Each new row independently checks ordered output equality against actual native controls, observed throughput '
         'and per-rank realized capacities. Native Identity and other native canonical/original-rank configurations '
         'are shown explicitly. Strict diagnostic rows remain diagnostic, including the V3 same-capacity native control '
         'with one difference, whose observed comparison is separately labelled. Static and offline results are not '
         'included as online AERO coverage. The earlier GLM04 exact Prover and all previous results remain archived.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root,a.results,a.out)
