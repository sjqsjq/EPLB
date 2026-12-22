"""Check chronological per-rank host traces and original first-window plans."""
import argparse
import csv
from pathlib import Path

from qwen_prover_book_report import check, save


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def audit_trace(folder, label):
    events = read(folder / 'events.csv')
    finishes = read(folder / 'finish_samples.csv') if (folder / 'finish_samples.csv').exists() else []
    phases = read(folder / 'window_phases.csv') if finishes else []
    chunks = read(folder / 'route_chunks.csv') if finishes else []
    clocks, window_rows, commits = [], [], []
    for rank in range(8):
        own = [r for r in events if int(r['rank']) == rank]
        forwards = sorted((r for r in own if r['op']=='run_batch'),key=lambda r:float(r['start_ms']))
        check(len({r['forward'] for r in forwards})==len(forwards),'Duplicate forward number')
        check(all(float(a['end_ms'])<=float(b['start_ms']) for a,b in zip(forwards,forwards[1:])), 'Overlapping forwards')
        clocks.append(dict(trace=label,rank=rank,completed_run_batch_before_client=sum(float(r['end_ms'])<=0 for r in forwards),
                           run_batch_crossing_client_start=sum(float(r['start_ms'])<0<float(r['end_ms']) for r in forwards),
                           first_measured_run_batch_ms=min(float(r['start_ms']) for r in forwards if float(r['start_ms'])>=0)))
        stage, install, commit = ([r for r in own if r['op']==op] for op in ('stage','install','commit'))
        check(len(stage)==len(install)==len(commit)>0,'Missing transaction phase')
        for index,(a,b,c) in enumerate(zip(stage,install,commit)):
            begin,end=float(a['start_ms']),float(a['end_ms'])
            ci,ce=float(c['start_ms']),float(c['end_ms'])
            ii,ie=float(b['start_ms']),float(b['end_ms'])
            check(begin<=end<=ci<=ii<=ie<=ce,'Invalid stage/commit/install ordering')
            if index+1<len(stage):check(ce<=float(stage[index+1]['start_ms']),'Overlapping transactions')
            commits.append(dict(trace=label,rank=rank,commit_index=index+1,stage_start_ms=begin,stage_end_ms=end,
                                commit_start_ms=ci,install_start_ms=ii,install_end_ms=ie,commit_end_ms=ce))
        if not finishes:
            continue
        for window in (1,2):
            f=sorted((r for r in finishes if int(r['rank'])==rank and int(r['window'])==window),key=lambda r:int(r['forward']))
            p=[r for r in phases if int(r['rank'])==rank and int(r['window'])==window]
            check(len(f)==16 and len({r['forward'] for r in f})==16,'Missing or duplicate finish sample')
            check(all(float(r['entry_ms'])<=float(r['begin_ms'])<=float(r['end_ms']) for r in f),'Invalid finish sample order')
            expected=['window_route_flush','window_metadata_readback','window_logical_readback']
            if window==1:expected.extend(('window_live_weight_views','window_weight_rendezvous'))
            expected.extend(('window_audit_remainder','window_headroom_policy','window_search','window_clear_counts'))
            check([r['op'] for r in p]==expected,'Missing, duplicate or unordered window phase')
            check(all(float(a['end_ms'])<=float(b['start_ms']) for a,b in zip(p,p[1:])), 'Overlapping window phases')
            check(float(f[-1]['end_ms'])<=float(p[0]['start_ms']),'Route flush preceded final sample')
            prior=[r for r in f if float(r['end_ms'])<=0]
            measured=[r for r in f if float(r['entry_ms'])>=0]
            check(len(prior)+len(measured)==len(f),'Sample crossed measurement start')
            item=dict(trace=label,rank=rank,window=window,finish_calls_before_client=len(prior),finish_calls_during_client=len(measured),
                      sealed_before_client=sum(int(r['sealed']) for r in prior),sealed_during_client=sum(int(r['sealed']) for r in measured),
                      unique_phase_count=len(p),route_flush_start_ms=p[0]['start_ms'],route_flush_end_ms=p[0]['end_ms'],
                      planning_ms=next(r['duration_ms'] for r in p if r['op']=='window_search'),phase_end_ms=p[-1]['end_ms'])
            if window==1:
                chunk=[r for r in chunks if int(r['rank'])==rank and r['chunk']=='1']
                check(len(chunk)==1,'First actual chunk not unique')
                ch=chunk[0]
                check(float(p[0]['start_ms'])<=float(ch['begin_ms'])<=float(ch['collective_start_ms'])<=float(ch['collective_end_ms'])<=float(ch['end_ms'])<=float(p[0]['end_ms']), 'First collective outside route flush')
                check(int(ch['count'])==sum(int(r['sealed']) for r in f),'First real chunk differs from sealed samples')
                check(float(p[-1]['end_ms'])<=float(stage[0]['start_ms']),'First staging preceded planning')
                item.update(first_chunk_samples=ch['count'],first_collective_host_ms=ch['collective_host_ms'],first_stage_start_ms=stage[0]['start_ms'],first_commit_start_ms=commit[0]['start_ms'])
            else:item.update(first_chunk_samples=None,first_collective_host_ms=None,first_stage_start_ms=None,first_commit_start_ms=None)
            window_rows.append(item)
    return clocks,window_rows,commits


def audit_profile(folder,label):
    w=read(folder/'windows.csv');first=[r for r in w if r['window']=='1'];check(len(first)==1,'First window not unique')
    profile=read(folder/'profile.csv'); keys=[(int(r['rank']),int(r['window'])) for r in profile]
    check(len(keys)==len(set(keys)),'Duplicate rank/window profile')
    for win in {v[1] for v in keys}:
        group=[r for r in profile if int(r['window'])==win]
        check({int(r['rank']) for r in group}==set(range(8)) and len({r['plan_sha256'] for r in group})==len({r['layout_sha256'] for r in group})==1,'Inconsistent rank plan/layout')
    startup={r['rank']:r for r in read(folder/'startup.csv')}; kv={r['rank']:r for r in read(folder/'kv_ranks.csv')}
    rows=[]
    for r in profile:
        if r['window']=='1':
            rows.append(dict(variant=label,rank=r['rank'],first_window_samples=first[0]['samples'],planned_pairs=first[0]['planned_pairs'],
                             plan_sha256=r['plan_sha256'],layout_sha256=r['layout_sha256'],cache_event=r['cache_event'],
                             acquire_host_ms=r['acquire_ms'],stage_host_ms=r['stage_host_ms'],commit_host_ms=r['weight_commit_host_ms'],
                             start_to_measuring_s=startup[r['rank']]['start_to_measuring_s'],kv_pool_tokens=kv[r['rank']]['kv_pool_tokens'],
                             same_sample_inputs_across_variants='unknown'))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    clocks=[];windows=[];commits=[];profiles=[]
    for label in ('q235-host-trace-128-01','q235-host-window-trace-128-01'):
        c,w,t=audit_trace(a.results/label,label);clocks.extend(c);windows.extend(w);commits.extend(t)
    for name in ('round','prebuild','round-window-trace'):
        profiles.extend(audit_profile(a.results/f'q235-prover-book-128-ipc-{name}',name))
    a.out.mkdir(parents=True,exist_ok=False)
    for file,data in (('clock.csv',clocks),('window_order.csv',windows),('commit_order.csv',commits),('first_plan.csv',profiles)):
        save(a.out/file,list(data[0]),data)
    (a.out/'provenance.md').write_text('CPU verification of the existing audited relative-host-clock and IPC profile exports. Every traced rank and transaction is checked for unique forward numbers and nonoverlapping ordered stage/install/commit intervals. For the detailed trace every first-two-window phase and forward-end sample is checked; the first real chunk is nested in its route flush and equals the actual sealed sample count. Measurement-start-relative times distinguish premeasurement forwards and sealed samples from those under client measurement. A sealed histogram row need not be an eligible nonempty planner sample. The detailed trace seals eight first-window rows (two before and six during client measurement), while its planner reports six samples. Exact excluded-row identities are unavailable without saved per-row valid counts; the six reported samples are not presumed identical to the six post-start rows. Original round/prebuild profiles have first-window counts and all-rank plan hashes, but lack detailed host clocks and per-sample route data, so equality of their actual input samples is unknown. Startup duration and KV capacity are reported separately. All intervals are CPU host clocks, not GPU idle durations. No new GPU experiment.\n')
