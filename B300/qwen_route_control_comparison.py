"""Compare actual LOCAL-060 policy controls with their appropriate source-matched reference."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

from qwen_dual_supplement import method_for, verify_service, verify_control
from qwen_extended_variant import output_agreement
from qwen_prover_book_report import check, engine, export, run, save, timings, timeline

GROUPS={'fixed':('prepared','fixed16','fixed32','fixed64'),
        'metric':('padded','raw'), 'calibrated':('prepared','datafore','moetuner'),
        'sampling':('sampling-control','quiet1','recover16')}


def folder_name(arm):
    if arm=='prepared':
        return 'q235-prover-book-256-ipc-round-late-prepare-8'
    if arm in ('sampling-control','quiet1','recover16'):
        return 'q235-prover-book-256-sampling-'+arm.removeprefix('sampling-')
    return f'q235-prover-book-256-{arm}'


def report(private,results,out,group):
    raw={}; events={}; manifests={}; summaries=[]; schedules=[]; windows=[]; commits=[]
    for arm in GROUPS[group]:
        label=folder_name(arm);folder=private/label;method='aero' if arm=='prepared' or group=='sampling' else method_for(arm)
        path=folder/'runs'/f'prefill-prover_book-01-{method}'
        raw[arm]=export.read_run(path/'done.json');row=raw[arm][0]
        verify_service(path,row,concurrency=256)
        if group=='sampling':
            from qwen_sampling_ablation import verify_control as verify_sampling
            import qwen_prover_book_report as pb
            verify_sampling(path,arm.removeprefix('sampling-'),pb)
        elif arm!='prepared':verify_control(path,arm,row)
        events[arm]=timings(path,row);manifests[arm]=run.read(folder/'manifest.json')
        with (results/label/'segments.csv').open() as f:
            for r in csv.DictReader(f):
                check(int(r['matching_requests'])==int(r['requests']),'Archived segment mismatch')
                summaries.append(dict(arm=arm,domain=r['domain'],requests=r['requests'],matching_outputs=r['matching_requests'],
                                      req_s=r['requests_per_s'],mean_ttft_ms=r['mean_ttft_ms'],p90_ttft_ms=r['p90_ttft_ms']))
        with (results/label/'kv.csv').open() as f:
            kv,=csv.DictReader(f)
        schedules.append(dict(arm=arm,kv_tokens=kv['min_kv_pool_tokens'],**{k:row[k] for k in ('windows','sampled_forwards','searches','candidate_checks','planned_pairs','issued_plans','commits','committed_pairs','staging_skips','host_ms','warning_count','migration_outcome')}))
        if group=='sampling':
            schedules[-1].update(QUIET=row['QUIET'],TRACK=row['TRACK'],RECOVER=row['RECOVER'])
        if not row['windows']:
            continue
        trace=timeline(path,events[arm],row); issued={r['window'] for r in trace if r['event']=='issue'}; complete={r['window'] for r in trace if r['event']=='commit'}
        prior_state='TRACK'
        for values in export.window_rows(path,row):
            r=dict(zip(export.WINDOW_FIELDS,values));w=r['window']
            if w in complete: reason='committed'
            elif w in issued: reason='issued_without_verified_commit'
            elif not r['samples']: reason='no_nonempty_sample'
            elif r['steps'] or r['checks']: reason='below_issue_threshold' if r['planned_pairs']<8 else 'unissued_plan'
            elif r['next_state']=='QUIET':
                reason='quiet_and_low_headroom' if r['headroom'] < 0.05/8 else 'quiet'
            elif r['next_state']!='FIXED' and r['headroom'] < 0.05/8:
                reason='low_headroom'
            else: reason='no_search_counter_scheduler_or_eligibility_gate'
            windows.append(dict(arm=arm,window=w,samples=r['samples'],state=r['next_state'],headroom=r['headroom'],checks=r['checks'],steps=r['steps'],planned_pairs=r['planned_pairs'],reason=reason))
            if group=='sampling':
                windows[-1]['prior_state']=prior_state
            prior_state=r['next_state']
        origin=run.read(path/'summary.json')['start_unix_ns']/1e9;book=events[arm][4096][0]
        ranks={r:[] for r in range(8)}
        for line in (path/'server.log').open(errors='replace'):
            rank=engine._RANK.search(line);match=engine._COMMIT.search(line)
            if rank and match:
                stamp=datetime.strptime(line[1:20],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()-origin
                ranks[int(rank[1])].append((stamp,int(match[1])))
        actual=[r for r in trace if r['event']=='commit']
        check(all(len(v)==len(actual)==row['commits'] for v in ranks.values()),'Incomplete rank commit chronology')
        for i,c in enumerate(actual):
            check(all(v[i][1]==c['pairs'] for v in ranks.values()),'Different rank pair counts')
            lo=max(v[i][0] for v in ranks.values());hi=lo+1
            commits.append(dict(arm=arm,commit_index=i+1,window=c['window'],pairs=c['pairs'],client_end_lower_s=lo,client_end_upper_s=hi,
                                book_end_lower_s=lo-book,book_end_upper_s=hi-book,phase='Prover' if hi<=book else 'Book' if lo>=book else 'boundary_unknown',
                                book_completed_low=sum(e[1]<lo for e in events[arm][4096:]),book_completed_high=sum(e[1]<hi for e in events[arm][4096:])))
    ref=GROUPS[group][0]
    for arm in GROUPS[group][1:]:
        check(manifests[arm]['config']==manifests[ref]['config'] and manifests[arm]['code_sha']==manifests[ref]['code_sha'],'Comparison source/runtime differs')
        check(output_agreement(raw[arm],raw[ref],events[arm],events[ref])==8192,'Ordered output comparison failed')
    pairs=[]; lookup={(r['arm'],r['domain']):r for r in summaries}
    for arm in GROUPS[group][1:]:
        # Prepared/padded is the numerator in every comparison.
        for domain in (r['domain'] for r in summaries if r['arm']==ref):
            numerator,denominator=(arm,ref) if group=='sampling' else (ref,arm)
            a,b=lookup[numerator,domain],lookup[denominator,domain]
            row=dict(arm=numerator,baseline=denominator,domain=domain,matching_outputs=a['matching_outputs'])
            for key in ('req_s','mean_ttft_ms','p90_ttft_ms'):
                row[key+'_change_pct']=100*(float(a[key])/float(b[key])-1)
            pairs.append(row)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (('summary.csv',summaries),('pairs.csv',pairs),('schedule.csv',schedules),('windows.csv',windows),('commit_timing.csv',commits)):
        if rows:save(out/name,list(rows[0]),rows)
    (out/'provenance.md').write_text(f'LOCAL-060 {group} C256 comparison. Same source and deployment manifests within group, identical frozen 8192 ordered inputs and exact outputs. All AERO arms use verified post-KV preparation and actual migration plan/commit evidence; calibrated static arms use the same base service with independently calibrated verified placement-specific loader overlay. Direct service timings and actual checks, plans, commits, and skipped windows retained. For adaptive no-search windows, logged QUIET state and normalized headroom below the source threshold 0.05/8 establish sufficient scheduling gates; remaining no-search windows retain an unknown scheduler/eligibility cause. Complete commit timing uses actual last rank log timestamp, with one-second bounds relative to the true client and Book starts. No time-subtracted performance estimates; one independent run per policy.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('results',type=Path);p.add_argument('out',type=Path);p.add_argument('--group',choices=GROUPS,required=True)
    a=p.parse_args();report(a.private,a.results,a.out,a.group)
