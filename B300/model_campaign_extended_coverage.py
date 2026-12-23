"""Extend the existing four-model formal table with actual matched-load controls and static diagnostics."""
import argparse
from pathlib import Path
import json

import client
from model_campaign_latest_coverage import table, records, pool, row
from model_formal_arm_report import write_csv
import run


def report(root,results,out):
    private=(root/'private').resolve();rows=table(results/'multi-model-formal-coverage-02/coverage.csv')
    cases=(('v3','v3-persistent-c256-chunk32768-01','native',32768,'legacy persistent eight'),
           ('v41flash','v41flash-native-c256-02','identity',16384,'Flash20 default DeepEP'),
           ('v41flash','v41flash-native-c256-chunk32768-01','identity',32768,'Flash20 default DeepEP'))
    for mid,session,native_arm,chunk,configuration in cases:
        folder=private/session;native=folder/native_arm;aero=folder/'aero';n=run.read(native/'summary.json');a=run.read(aero/'summary.json');g=run.read(aero/'gate.json')
        observed,ref=records(aero),records(native)
        if len(observed)!=4096 or len(ref)!=4096 or any('error' in r for r in observed+ref):raise ValueError('Incomplete actual paired control')
        exact=round(4096*client.agreement(observed,ref));same=pool(aero,mid,'aero')==pool(native,mid,'identity') and pool(aero,mid,'aero') is not None
        old=private/('v3-fixed-cohort-10' if mid=='v3' else 'v41flash-fixed-cohort-20')
        cross=[round(4096*client.agreement(observed,records(old/f'prover-{arm}'))) for arm in ('identity','repeat')]
        if exact!=4096 or not g['definitely_timed_commits']:raise ValueError('Actual timed paired result differs from archived evidence')
        rows.append(dict(model='DeepSeek-V3' if mid=='v3' else 'DeepSeek-V4.1-Flash',domain='prover',concurrency=256,
            scope='validated_online_same_capacity' if g['passed'] and same else 'diagnostic_capacity_difference',completed=a['completed'],
            exact_to_identity=exact,native_identity_req_s=n['requests_per_s'],actual_aero_req_s=a['requests_per_s'],pct_vs_identity=row(n['requests_per_s'],a['requests_per_s']),
            same_identity_pool=same,definitely_timed_commits=g['definitely_timed_commits'],definitely_timed_pairs=g['definitely_timed_pairs'],
            native_identity_canonical=1 if mid=='v3' else 0,native_identity_original_rank=1 if mid=='v3' else 0,
            source=session+'-paired',global_chunked_prefill=chunk,configuration=configuration,
            old_c128_identity_exact=cross[0],old_c128_repeat_exact=cross[1],native_mean_ttft_ms=n['mean_ttft_ms'],aero_mean_ttft_ms=a['mean_ttft_ms']))
    fields=list(rows[0])+sorted({k for r in rows for k in r}-set(rows[0]))
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'coverage.csv',[{k:r.get(k) for k in fields} for r in rows])
    controls=[]
    flash=table(results/'v41flash-static-fit-no-replica-01/summary.csv')[0];fg=run.read(results/'v41flash-static-fit-no-replica-01/gate.json')
    v3=table(results/'v3-static-fit-no-replica-01/summary.csv')[0]
    controls.append(dict(model='DeepSeek-V4.1-Flash',scope='validated_static_control',completed=flash['completed'],exact_identity=flash['exact_to_native_identity'],exact_repeat=flash['exact_to_native_repeat'],same_capacity=fg['actual_same_native_pools'],actual_online_updates=flash['actual_online_updates'],observed_native_req_s=flash['native_identity_requests_per_s'],observed_static_req_s=flash['observed_requests_per_s'],observed_pct_vs_native=flash['observed_pct_vs_identity'],source='v41flash-static-fit-no-replica-01'))
    controls.append(dict(model='DeepSeek-V3',scope='diagnostic_static_output_difference',completed=v3['actual_completed'],exact_identity=v3['exact_to_native_identity'],exact_repeat=v3['exact_to_native_repeat'],same_capacity=v3['actual_same_capacity'],actual_online_updates=v3['actual_online_updates'],observed_native_req_s=v3['actual_native_identity_req_s'],observed_static_req_s=v3['observed_req_s'],observed_pct_vs_native=row(float(v3['actual_native_identity_req_s']),float(v3['observed_req_s'])),source='v3-static-fit-no-replica-01'))
    write_csv(out/'static-controls.csv',controls)
    (out/'provenance.md').write_text('Preserves the eight previously audited four-model two-domain formal rows and independently '
        'adds actual C256 high-prefill paired variants with fresh same-concurrency native references. Actual ordered request outputs '
        'and per-rank capacities are rechecked from private data. Cross-C128 equality is separate from fresh paired equality. '
        'Flash C256 capacity differences remain diagnostic; V3 high-prefill is a fresh exact same-capacity strict negative. '
        'Static controls are separately identified, never counted as online coverage. The actual FP8 grouped operator and '
        'DeepEP synthetic results remain separate in their original archives.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();report(a.root,a.results,a.out)
