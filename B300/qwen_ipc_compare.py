"""Compare same-patched-revision IPC timing variants with exact output verification."""
import argparse
import csv
from pathlib import Path
import statistics

if __package__:
    from . import export, qwen_prover_book_report as pb, run
else:
    import export, qwen_prover_book_report as pb, run


def load_csv(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def compare(off,on,off_report,on_report,out):
    baseline=run.read(off/'variant.json'); treatment=run.read(on/'variant.json')
    pb.check(baseline['concurrency']==treatment['concurrency'] and baseline['patch_sha256']==treatment['patch_sha256'],
             'Variant patch/concurrency mismatch')
    old_flags,new_flags=baseline['flags'],treatment['flags']
    reuse_pair=(old_flags['AERO_REUSE_IPC']=='0' and new_flags['AERO_REUSE_IPC']=='1')
    event_pair=(old_flags['AERO_REUSE_IPC']==new_flags['AERO_REUSE_IPC']=='1' and
                old_flags.get('AERO_IPC_CACHE_ROUND')==new_flags.get('AERO_IPC_CACHE_ROUND')=='1' and
                old_flags.get('AERO_FORWARD_EVENT')=='0' and new_flags.get('AERO_FORWARD_EVENT')=='1')
    prebuild_pair=(old_flags['AERO_REUSE_IPC']==new_flags['AERO_REUSE_IPC']=='1' and
                   old_flags.get('AERO_IPC_CACHE_ROUND')==new_flags.get('AERO_IPC_CACHE_ROUND')=='1' and
                   old_flags.get('AERO_FORWARD_EVENT')==new_flags.get('AERO_FORWARD_EVENT')=='0' and
                   old_flags.get('AERO_PREBUILD_IPC')=='0' and new_flags.get('AERO_PREBUILD_IPC')=='1')
    pb.check(old_flags['AERO_VERIFY_MIGRATION_BYTES']==new_flags['AERO_VERIFY_MIGRATION_BYTES']=='0' and
             (reuse_pair or event_pair or prebuild_pair),'Expected matched timed reuse or reader-event comparison')
    old_label,new_label=('round','prebuild') if prebuild_pair else ('round','event') if event_pair else ('off','reuse')
    results=[]; timelines=[]
    for folder in (off,on):
        path=folder/'runs/prefill-prover_book-01-aero'
        record=export.read_run(path/'done.json'); row=record[0]
        pb.verify_service(path,row,concurrency=baseline['concurrency'])
        events=pb.timings(path,row)
        results.append((record,events))
        timelines.append([(r['window'],r['pairs']) for r in pb.timeline(path,events,row) if r['event']=='commit'])
    pb.check(all(a[3]==b[3] for a,b in zip(results[0][1],results[1][1])), 'Paired input order differs')
    pair=export.compare(results[1][0],results[0][0]); matched=pair['matching_requests']
    rows=[]
    bounds={'full':(0,8192),'prover':(0,4096),'book':(4096,8192),
            'prover_first768':(0,768),'prover_remaining3328':(768,4096),
            'book_first768':(4096,4864),'book_remaining3328':(4864,8192)}
    segment0={r['domain']:r for r in load_csv(off_report/'segments.csv')}
    segment1={r['domain']:r for r in load_csv(on_report/'segments.csv')}
    pb.check(segment0.keys()==segment1.keys(),'Profile segment mismatch')
    for domain,old in segment0.items():
        new=segment1[domain]; pb.check(old['requests']==new['requests'],'Segment count mismatch')
        lo,hi=bounds[domain]
        count=sum(a==b for a,b in zip(results[0][0][1][lo:hi],results[1][0][1][lo:hi]))
        row=dict(domain=domain,requests=int(old['requests']),matching_outputs=count)
        for name in ('requests_per_s','mean_ttft_ms','p50_ttft_ms','p90_ttft_ms','p95_ttft_ms','p99_ttft_ms'):
            a,b=float(old[name]),float(new[name]); row.update({f'{old_label}_{name}':a,f'{new_label}_{name}':b,f'change_pct_{name}':100*(b/a-1)})
        rows.append(row)
    phases=[]
    for mode,folder in ((old_label,off_report),(new_label,on_report)):
        profile=load_csv(folder/'profile.csv')
        startup_rows={int(r['rank']):r for r in load_csv(folder/'startup.csv')} if (folder/'startup.csv').is_file() else {}
        kv_rows={int(r['rank']):r for r in load_csv(folder/'kv_ranks.csv')} if (folder/'kv_ranks.csv').is_file() else {}
        for rank in range(8):
            records=[r for r in profile if int(r['rank'])==rank]
            pb.check(records,'Missing rank profile')
            aggregate=dict(mode=mode,rank=rank,transactions=len(records),
                cache_hits=sum(r['cache_event']=='cache_hit' for r in records),
                cache_allocations=sum(r['cache_event']=='cache_allocate' for r in records),
                first_acquire_ms=float(records[0]['acquire_ms']),
                subsequent_acquire_ms_mean=statistics.mean(float(r['acquire_ms']) for r in records[1:]) if len(records)>1 else None,
                prebuild_reserved_bytes=startup_rows.get(rank,{}).get('prebuild_reserved_bytes',''),
                prebuild_host_ms=startup_rows.get(rank,{}).get('prebuild_host_ms',''),
                start_to_measuring_s=startup_rows.get(rank,{}).get('start_to_measuring_s',''),
                kv_pool_tokens=kv_rows.get(rank,{}).get('kv_pool_tokens',''),
                event_waits=sum(r.get('wait_mode')=='event' for r in records),
                max_requested_bytes=max(int(r['requested_bytes']) for r in records),
                max_allocated_staging_bytes=max(int(r['allocated_staging_bytes']) for r in records))
            for field in ('describe_ms','acquire_ms','enqueue_ms','wait_ms','install_ms','rendezvous_ms','stage_host_ms','weight_commit_host_ms','metadata_host_ms'):
                values=[float(r[field]) for r in records]
                aggregate.update({f'{field}_sum':sum(values),f'{field}_mean':statistics.mean(values)})
            phases.append(aggregate)
    out.mkdir(parents=True,exist_ok=False)
    pb.save(out/'summary.csv',list(rows[0]),rows)
    pb.save(out/'profile.csv',list(phases[0]),phases)
    (out/'provenance.md').write_text('\n'.join([
        f'# C{baseline["concurrency"]} same-patch {old_label} versus {new_label}','',
        f'Revision `{results[0][0][0]["code_sha"]}`; isolated patch `{baseline["patch_sha256"]}`; frozen workload verified in exact order.',
        f'{old_label} flags `{baseline["flags"]}`; {new_label} flags `{treatment["flags"]}`.',
        f'Exact single-token agreement {matched}/8192. Original Identity agreement checked separately in per-arm reports.',
        f'Actual recorded (window,pairs) sequences: {old_label} {timelines[0]}, {new_label} {timelines[1]}.',
        'Matching counts alone do not establish identical expert permutations, batch composition, or migration causality. The primary comparisons are end-to-end.',
        'All timing rows include full stream, domains and fixed first-768/remaining-3328 cohorts. Cohort spans may overlap; full stream is primary.',
        'Profile totals/means are per-rank host timings; stage allocation bytes are staging reservation, and wait includes cross-rank rendezvous. Byte-check diagnostic time excluded.',
        'All positive and negative comparisons retained. Original requests/logs are private.','']))
    return pair


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('off',type=Path);p.add_argument('reuse',type=Path)
    p.add_argument('off_report',type=Path);p.add_argument('reuse_report',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();pair=compare(a.off,a.reuse,a.off_report,a.reuse_report,a.out)
    print('same-revision throughput gain pct',pair['throughput_gain_pct'],'exact outputs',pair['matching_requests'])
