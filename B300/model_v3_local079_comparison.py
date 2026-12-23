"""Assemble actual LOCAL-079 arm observations plus the preserved long one-shot pair."""
import argparse, csv, json, math
from pathlib import Path
from model_formal_arm_report import write_csv
import client
import run


def summarize(repo,root,out):
    private=(root/'private').resolve();results=repo/'B300/results';rows=[]
    for folder in sorted(results.glob('v3-local079-*-01')):
        if not (folder/'summary.json').exists():continue
        s=run.read(folder/'summary.json');partial=folder/'partial-rebalance-evidence.json'
        if partial.exists():
            verified=run.read(partial);s['actual_timed_eplb_events']=verified['actual_complete_all_rank_rebalances'];s['actual_native_rebalance_host_s']=sum(verified['actual_rank0_rebalance_host_s'])
        flow=s['flow'];arm=s['arm'];rate=s.get('requests_per_s');native=s.get('reference_req_s');valid=bool(s.get('actual_complete') and s.get('actual_backend_verified') and s.get('actual_same_target_pool') and s.get('reference_workload_same'))
        rows.append(dict(flow=flow,arm=arm,scope='valid_matched' if valid else 'diagnostic',completed=s.get('completed'),duration_s=s.get('duration_s'),requests_per_s=rate,reference_arm=s.get('reference_arm','identity'),
            native_requests_per_s=native,change_pct=100*(rate/native-1) if rate and native else None,mean_ttft_ms=s.get('mean_ttft_ms'),p90_ttft_ms=s.get('p90_ttft_ms'),
            pool_equal=s.get('actual_same_target_pool'),native_output_exact=s.get('output_matches_native'),timed_aero_commits=s.get('actual_timed_aero_commits'),
            timed_aero_pairs=s.get('actual_timed_aero_pairs'),timed_eplb_rebalances=s.get('actual_timed_eplb_events'),policy_stop_verified=s.get('actual_near_policy_stop_verified'),migration_host_ms=s.get('migration_host_ms'),plan_wall_ms=s.get('actual_plan_wall_ms'),native_rebalance_host_s=s.get('actual_native_rebalance_host_s'),result_path=str(folder.relative_to(repo))))
    path=private/'v3-native-one-shot-300-01-16384';base=run.read(path/'identity/summary.json')['requests_per_s']
    for arm in ('identity','aero'):
        dest=path/arm;s=run.read(dest/'summary.json');a=run.read(dest/'audit.json');r=[json.loads(x) for x in (dest/'requests.jsonl').open()];ttft=sorted(x['ttft_ms'] for x in r);gate=run.read(dest/'throughput-gate.json') if arm=='aero' else run.read(dest/'native-gate.json')
        rows.append(dict(flow='prover',arm='oneshot' if arm=='aero' else 'identity',scope='valid_matched',completed=s['completed'],duration_s=s['duration_s'],requests_per_s=s['requests_per_s'],reference_arm='identity',native_requests_per_s=base,
            change_pct=100*(s['requests_per_s']/base-1),mean_ttft_ms=s['mean_ttft_ms'],p90_ttft_ms=ttft[math.ceil(.9*len(ttft))-1],pool_equal=True,
            native_output_exact=gate.get('actual_output_exact_to_native_identity',s['completed']),timed_aero_commits=a['commits'],timed_aero_pairs=a['committed_pairs'],timed_eplb_rebalances=0,policy_stop_verified=False,migration_host_ms=a['host_ms'],plan_wall_ms=None,native_rebalance_host_s=0,result_path=f'B300/results/v3-native-one-shot-300-01-16384-{arm}'))
    out.mkdir(exist_ok=True,parents=True);write_csv(out/'summary.csv',sorted(rows,key=lambda r:(r['flow'],r['arm'])))
    dual_rows=[]
    reference=results/'v3-local079-dual-identity-01'/'phase-metrics.csv'
    if reference.exists():
        with reference.open() as fp:
            native_phases={row['phase']:row for row in csv.DictReader(fp)}
        for row in sorted(rows,key=lambda r:r['arm']):
            if row['flow']!='dual' or row['scope']!='valid_matched':continue
            phase_path=repo/row['result_path']/'phase-metrics.csv'
            if not phase_path.exists():continue
            with phase_path.open() as fp:
                for phase in csv.DictReader(fp):
                    native=native_phases[phase['phase']]
                    metrics=('full_phase_req_s','first_512_req_s','remaining_req_s')
                    dual_rows.append(dict(arm=row['arm'],**phase,
                        **{f'{metric}_change_pct':100*(float(phase[metric])/float(native[metric])-1) for metric in metrics},
                        full_stream_duration_s=row['duration_s'],full_stream_aero_commits=row['timed_aero_commits'],full_stream_aero_pairs=row['timed_aero_pairs'],
                        full_stream_plan_wall_ms=row['plan_wall_ms'],full_stream_migration_host_ms=row['migration_host_ms'],
                        result_path=row['result_path']))
    write_csv(out/'dual-phase.csv',dual_rows)
    decode_rows=[]
    for row in sorted(rows,key=lambda r:r['arm']):
        if row['flow']!='decode':continue
        actual_path=private/f"v3-local079-decode-{row['arm']}-01"/'summary.json'
        if not actual_path.exists():continue
        actual=run.read(actual_path)
        metrics=('output_len','output_tokens','output_tokens_per_s','mean_tpot_ms','p95_tpot_ms','p95_ttft_ms','duration_s')
        decode_rows.append(dict(arm=row['arm'],scope=row['scope'],completed=row['completed'],
            requests_per_s=row['requests_per_s'],change_pct=row['change_pct'],
            **{metric:actual.get(metric) for metric in metrics},
            native_output_exact=row['native_output_exact'],timed_aero_commits=row['timed_aero_commits'],
            timed_eplb_rebalances=row['timed_eplb_rebalances'],result_path=row['result_path']))
    write_csv(out/'decode-metrics.csv',decode_rows)
    repeat_result=next((row for row in decode_rows if row['arm']=='repeat' and row['scope']=='valid_matched'),None)
    if repeat_result:
        repeat_folder=private/'v3-local079-decode-repeat-01'
        reference=[json.loads(line) for line in (repeat_folder/'requests.jsonl').open()]
        agreement=[]
        for row in decode_rows:
            if row['scope']!='valid_matched':continue
            folder=private/f"v3-local079-decode-{row['arm']}-01"
            actual=[json.loads(line) for line in (folder/'requests.jsonl').open()]
            exact=round(len(actual)*client.agreement(actual,reference))
            agreement.append(dict(arm=row['arm'],completed=len(actual),output_exact_to_native_first=row['native_output_exact'],
                                  output_exact_to_native_repeat=exact,repeat_agreement_fraction=exact/len(actual),
                                  result_path=row['result_path']))
        write_csv(out/'decode-repeat-agreement.csv',agreement)
    (out/'provenance.md').write_text('Actual single-arm full-stream native-combine V3 results under LOCAL-079 with the previous verified long Prover identity and one-shot arm retained. A matched label requires completed workload, real method evidence, same target KV pool, and matching workload identity; diagnostics and output differences are preserved. Duration is the full client measurement clock. Migration host time is accumulated host stage and commit work; blocking time requires separate critical-path evidence.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,required=True);a=p.parse_args();summarize(a.repo,a.root,a.out)
