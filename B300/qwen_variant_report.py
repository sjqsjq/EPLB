"""Export profiled IPC variant transactions, using only verified aggregate data."""
import argparse
from datetime import datetime
import json
import math
import re
from pathlib import Path

if __package__:
    from . import qwen_extended_arm as arm, qwen_extended_variant as variant, qwen_prover_book_report as pb, run
else:
    import qwen_extended_arm as arm, qwen_extended_variant as variant, qwen_prover_book_report as pb, run


NUM = r'([\d.]+)'
STAGE = re.compile(r'\[AERO-IPC-PROF\] stage rank=(\d+) describe_ms='+NUM+r' acquire_ms='+NUM+r' enqueue_ms='+NUM+r' requested=(\d+)(?: plan_sha256=([a-f0-9]{64}))?')
CACHE = re.compile(r'\[AERO-IPC-PROF\] (cache_hit|cache_allocate) rank=(\d+) requested=(\d+) capacity=(\d+)')
INSTALL = re.compile(r'\[AERO-IPC-PROF\] install rank=(\d+) wait_ms='+NUM+r' install_ms='+NUM+r' rendezvous_ms='+NUM+r'(?: wait_mode=(event|device))?')
COMMIT = re.compile(r'\[AERO-IPC-PROF\] commit stage_ms='+NUM+r' weight_commit_ms='+NUM+r' metadata_ms='+NUM+r'(?: layout_sha256=([a-f0-9]{64}))?')
PREBUILD = re.compile(r'\[AERO-IPC-PROF\] prebuild rank=(\d+) capacity=(\d+) host_ms='+NUM)
PLAN = re.compile(r'\[AERO-IPC-PROF\] plan window=(\d+) plan_ms='+NUM+r' pairs=(\d+)')


def profile(path, commits, reuse, events):
    records={r:dict(stage=[],install=[],commit=[],cache=[]) for r in range(8)}
    plans=[]
    with (path/'server.log').open(errors='replace') as logfile:
        for line in logfile:
            rank_match=pb.engine._RANK.search(line)
            if not rank_match:
                continue
            rank=int(rank_match[1]); record=records[rank]
            if m:=STAGE.search(line):
                pb.check(rank==int(m[1]),'Stage rank mismatch')
                record['stage'].append((float(m[2]),float(m[3]),float(m[4]),int(m[5]),m[6] or ''))
            elif m:=INSTALL.search(line):
                pb.check(rank==int(m[1]),'Install rank mismatch')
                record['install'].append((*map(float,m.groups()[1:4]),m[5] or 'device'))
            elif m:=COMMIT.search(line):
                record['commit'].append((*map(float,m.groups()[:3]),m[4] or ''))
            elif m:=CACHE.search(line):
                pb.check(rank==int(m[2]),'Cache rank mismatch')
                record['cache'].append((m[1],int(m[3]),int(m[4])))
            elif m:=PLAN.search(line):
                plans.append(dict(rank=rank,window=int(m[1]),plan_ms=float(m[2]),pairs=int(m[3])))
    windows=[r['window'] for r in events if r['event']=='commit']
    pb.check(len(windows)==commits,'Commit window count mismatch')
    result=[]
    for rank,record in records.items():
        pb.check(all(len(record[name])==commits for name in ('stage','install','commit')),
                 f'Rank {rank} missing phase profile')
        pb.check(len(record['cache'])==(commits if reuse else 0),f'Rank {rank} cache profile mismatch')
        for i,window in enumerate(windows):
            describe,acquire,enqueue,requested,plan_sha=record['stage'][i]
            wait,install,rendezvous,wait_mode=record['install'][i]
            begin,weight,metadata,layout_sha=record['commit'][i]
            cache,cache_requested,capacity=record['cache'][i] if reuse else ('disabled',requested,requested)
            pb.check(cache_requested==requested and capacity>=requested,'Cache capacity mismatch')
            result.append(dict(rank=rank,window=window,describe_ms=describe,acquire_ms=acquire,enqueue_ms=enqueue,
                requested_bytes=requested,cache_event=cache,allocated_staging_bytes=capacity,plan_sha256=plan_sha,layout_sha256=layout_sha,
                wait_ms=wait,install_ms=install,rendezvous_ms=rendezvous,wait_mode=wait_mode,stage_host_ms=begin,
                weight_commit_host_ms=weight,metadata_host_ms=metadata))
    for window in windows:
        records_for_window=[r for r in result if r['window']==window]
        pb.check(all(len({r[key] for r in records_for_window})==1 for key in ('plan_sha256','layout_sha256')),
                 'Cross-rank plan or layout digest mismatch')
    pb.check(plans and all(any(r['rank']==rank and r['window']==window for r in plans)
                           for rank in range(8) for window in windows),'Missing planning profiles')
    return result,plans


def startup(folder,path,prebuild,cap):
    records={}
    with (path/'server.log').open(errors='replace') as logfile:
        for line in logfile:
            if m:=PREBUILD.search(line):
                rank=pb.engine._RANK.search(line)
                pb.check(rank and int(rank[1])==int(m[1]) and int(m[1]) not in records,
                         'Duplicate or mismatched startup allocation')
                records[int(m[1])]=(int(m[2]),float(m[3]))
    if prebuild:
        pb.check(set(records)==set(range(8)) and all(size==cap for size,_ in records.values()),
                 'Prebuild did not reserve configured cap on all ranks')
    else:
        pb.check(not records,'Unexpected prebuilt allocation')
    with (folder/'progress.jsonl').open() as logfile:
        events=[json.loads(line) for line in logfile]
    begin=next(r for r in events if r['action']=='starting')
    measured=next(r for r in events if r['action']=='measuring')
    elapsed=(datetime.fromisoformat(measured['time'])-datetime.fromisoformat(begin['time'])).total_seconds()
    return [dict(rank=rank,prebuild_enabled=prebuild,prebuild_reserved_bytes=records.get(rank,(0,None))[0],
                 prebuild_host_ms=records.get(rank,(0,None))[1],start_to_measuring_s=elapsed)
            for rank in range(8)]


def historical(folder,reference):
    """Repeat exact-input/output check and compare the earlier four-arm controls by domain."""
    info=run.read(folder/'variant.json');c=info['concurrency']
    path=folder/'runs/prefill-prover_book-01-aero'
    item=arm.export.read_run(path/'done.json');row=item[0]
    pb.verify_service(path,row,concurrency=c);events=pb.timings(path,row)
    rows=[]
    for baseline in pb.METHODS:
        control_path=reference/'runs'/f'prefill-prover_book-01-{baseline}'
        control=arm.export.read_run(control_path/'done.json');base=control[0]
        pb.verify_service(control_path,base,concurrency=c)
        ref_events=pb.timings(control_path,base)
        matched=variant.output_agreement(item,control,events,ref_events)
        for domain,start,end in (('full',0,8192),('prover',0,4096),('book',4096,8192)):
            current,old=events[start:end],ref_events[start:end]
            duration=row['duration_s'] if domain=='full' else max(x[1] for x in current)-min(x[0] for x in current)
            base_duration=base['duration_s'] if domain=='full' else max(x[1] for x in old)-min(x[0] for x in old)
            a,b=sorted(x[2] for x in current),sorted(x[2] for x in old)
            p95=math.ceil(.95*len(a))-1;p99=math.ceil(.99*len(a))-1
            match=sum(x==y for x,y in zip(item[1][start:end],control[1][start:end]))
            if domain=='full':
                pb.check(match==matched,'Whole-stream agreement mismatch')
            rows.append(dict(domain=domain,historical_baseline=baseline,baseline_revision=base['code_sha'],
                variant_revision=row['code_sha'],requests=len(a),matching_requests=match,
                historical_req_s=len(b)/base_duration,variant_req_s=len(a)/duration,
                throughput_change_pct=100*(base_duration/duration-1),historical_p95_ms=b[p95],variant_p95_ms=a[p95],
                p95_change_pct=100*(a[p95]/b[p95]-1),historical_p99_ms=b[p99],variant_p99_ms=a[p99],
                p99_change_pct=100*(a[p99]/b[p99]-1)))
    return rows


def report(folder,out,reference):
    info=run.read(folder/'variant.json')
    c=info['concurrency']
    path=folder/'runs/prefill-prover_book-01-aero'
    row,comparison,kv,error=arm.report(folder,out,'aero',c,identity_folder=reference,early_cohorts=True)
    events=pb.timeline(path,pb.timings(path,row),row)
    phases,plans=profile(path,row['commits'],info['flags']['AERO_REUSE_IPC']=='1',events)
    pb.save(out/'profile.csv',list(phases[0]),phases)
    pb.save(out/'planning.csv',list(plans[0]),plans)
    prebuild=info['flags'].get('AERO_PREBUILD_IPC')=='1'
    starts=startup(folder,path,prebuild,int(row['staging_mib'])*1024**2)
    if prebuild:
        pb.check(all(r['cache_event']=='cache_hit' for r in phases),'Prebuilt mappings were unexpectedly replaced')
    pb.save(out/'startup.csv',list(starts[0]),starts)
    if info['flags'].get('AERO_FIRST_WAVE_TRACE') != '1':
        controls=historical(folder,reference)
        pb.save(out/'historical.csv',list(controls[0]),controls)
    if info['flags']['AERO_VERIFY_MIGRATION_BYTES']=='1':
        variant.audit_bytes(path,row['commits'])
    with (out/'provenance.md').open('a') as fp:
        fp.write(f'\nVariant flags `{info["flags"]}`, isolated patch SHA-256 `{info["patch_sha256"]}`.\n'
                 'Phase samples are per-rank host durations, with overlap and collective wait; they do not measure GPU idle time. '
                 'The allocation bytes column records the actual reserved IPC staging allocation, including packed noncontiguous tensors, not the general GPU peak. '
                 'All-rank profiles cover each actual commit. Startup allocation is separately recorded and occurs before measuring; the prebuild capacity is the configured cap. Historical control rows retain the earlier revision; timed variant pairs use the same patched revision. Byte-check run is diagnostic and excluded from timed comparison.\n')
        if info['flags'].get('AERO_FIRST_WAVE_TRACE') == '1':
            fp.write('First-wave host-clock tracing is enabled. This instrumented run is diagnostic and is excluded from performance comparisons.\n')
    hits=sum(r['cache_event']=='cache_hit' for r in phases)
    return row,comparison,hits


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--reference',type=Path,required=True)
    a=p.parse_args()
    row,pair,hits=report(a.folder,a.out,a.reference)
    print(row['requests_per_s'],row['commits'],row['committed_pairs'],pair['matching_requests'],'rank-cache hits',hits)
