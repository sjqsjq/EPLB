"""Export relative host-clock scheduler and migration intervals from the trace diagnostic."""
import argparse
import collections
import re
from pathlib import Path

if __package__:
    from . import qwen_prover_book_report as pb
else:
    import qwen_prover_book_report as pb

CLOCK = re.compile(r'\[AERO-HOST-CLOCK\] perf_ns=(\d+) wall_ns=(\d+)')
SCHED = re.compile(r'\[AERO-SCHED-TRACE\] op=(\w+) forward=(\d+) begin_ns=(\d+) end_ns=(\d+) queue=(\d+) idle_calls=(\d+)')
MIGRATE = re.compile(r'\[AERO-MIGRATION-TRACE\] op=(\w+) begin_ns=(\d+) end_ns=(\d+)')
WINDOW = re.compile(r'\[AERO-WINDOW-TRACE\] window=(\d+) op=(\w+) begin_ns=(\d+) end_ns=(\d+)')
FINISH = re.compile(r'\[AERO-FORWARD-END\] window=(\d+) forward=(\d+) entry_ns=(\d+) begin_ns=(\d+) end_ns=(\d+) chunk_before=(\d+) chunk_after=(\d+) sealed=(\d+)')
CHUNK = re.compile(r'\[AERO-ROUTE-CHUNK\] chunk=(\d+) count=(\d+) elements=(\d+) begin_ns=(\d+) end_ns=(\d+) collective_begin_ns=(\d+) collective_end_ns=(\d+) backend=(\w+) group=(\w+) members=([\d,-]+)')


def report(folder,out):
    path = folder/'runs/prefill-prover_book-01-aero'
    row = pb.export.read_run(path/'done.json')[0]
    pb.verify_service(path,row,concurrency=128)
    config = pb.run.read(folder/'variant.json')
    pb.check(config['flags']['AERO_FIRST_WAVE_TRACE']=='1','Missing diagnostic flag')
    client = pb.run.read(path/'summary.json')
    origin = client['start_perf_ns']
    wall_offset = client['start_unix_ns']-origin
    events = pb.timings(path,row)
    boundary = max(e[1] for e in events[:768])*1000
    completions = sorted(e[1]*1000 for e in events if e[1]*1000 <= boundary)
    gap,lo,hi = max((b-a,a,b) for a,b in zip(completions,completions[1:]))
    rows, clocks, finishes, chunks = [], {}, [], []
    def relative(value):
        return (int(value)-origin)/1e6
    with (path/'server.log').open(errors='replace') as log:
        for line in log:
            rank = pb.engine._RANK.search(line)
            if not rank:
                continue
            rank = int(rank[1])
            if m := CLOCK.search(line):
                pb.check(rank not in clocks,'Duplicate host clock anchor')
                clocks[rank] = int(m[2])-int(m[1])-wall_offset
                continue
            if m := FINISH.search(line):
                window,forward,entry,begin,end,before,after,sealed=m.groups()
                finishes.append(dict(rank=rank,window=window,forward=forward,entry_ms=relative(entry),
                    begin_ms=relative(begin),end_ms=relative(end),duration_ms=relative(end)-relative(begin),
                    chunk_before=before,chunk_after=after,sealed=sealed))
                continue
            if m := CHUNK.search(line):
                chunk,count,elements,begin,end,collective_begin,collective_end,backend,group,members=m.groups()
                chunks.append(dict(rank=rank,chunk=chunk,count=count,elements=elements,begin_ms=relative(begin),
                    end_ms=relative(end),duration_ms=relative(end)-relative(begin),backend=backend,group=group,members=members,
                    collective_start_ms=relative(collective_begin) if int(collective_begin) else None,
                    collective_end_ms=relative(collective_end) if int(collective_end) else None,
                    collective_host_ms=(int(collective_end)-int(collective_begin))/1e6 if int(collective_begin) else None))
                continue
            if m := SCHED.search(line):
                op,forward,begin,end,queue,idle = m.groups(); window=None
            elif m := MIGRATE.search(line):
                op,begin,end = m.groups(); forward=queue=idle=window=None
            elif m := WINDOW.search(line):
                window,op,begin,end=m.groups();forward=queue=idle=None
                op='window_'+op
            else:
                continue
            begin,end = (int(begin)-origin)/1e6,(int(end)-origin)/1e6
            pb.check(end>=begin,'Invalid host interval')
            rows.append(dict(rank=rank,op=op,forward=forward,window=window,start_ms=begin,end_ms=end,duration_ms=end-begin,
                             queue=queue,idle_calls=idle,overlap_client_gap_ms=max(0,min(end,hi)-max(begin,lo))))
    pb.check(set(clocks)==set(range(8)) and all(abs(n)<50_000_000 for n in clocks.values()),'Host clock anchors disagree')
    groups = collections.defaultdict(list)
    for record in rows:
        groups[(record['rank'],record['op'])].append(record)
    for rank in range(8):
        for op in ('stage','install','commit'):
            pb.check(len(groups[(rank,op)])==row['commits'],'Missing actual migration host intervals')
        pb.check(groups[(rank,'run_batch')],'Missing scheduler forward trace')
        if config['flags'].get('AERO_WINDOW_PHASE_TRACE')=='1':
            for op in ('route_flush','metadata_readback','logical_readback','headroom_policy','search','clear_counts'):
                pb.check(len(groups[(rank,'window_'+op)])==2,'Missing first two window phase intervals')
            pb.check({r['window'] for r in finishes if r['rank']==rank}=={'1','2'},'Missing forward-end sample traces')
            pb.check([r['chunk'] for r in chunks if r['rank']==rank]==['1','2'],'Missing first two actual aggregate chunks')
    rank_rows=[]
    for (rank,op), records in groups.items():
        first = [r for r in records if r['start_ms']<=boundary and r['end_ms']>=0]
        if not first:
            continue
        longest = max(first,key=lambda r:r['duration_ms'])
        rank_rows.append(dict(rank=rank,op=op,total_records=len(records),first768_records=len(first),
                              first768_max_duration_ms=longest['duration_ms'],longest_start_ms=longest['start_ms'],
                              longest_end_ms=longest['end_ms'],client_gap_overlap_ms=sum(r['overlap_client_gap_ms'] for r in first),
                              trace_last_end_ms=max(r['end_ms'] for r in records)))
    forward_gaps=[]
    for rank in range(8):
        forwards=sorted(groups[(rank,'run_batch')],key=lambda r:r['start_ms'])
        for a,b in zip(forwards,forwards[1:]):
            if b['start_ms']<0 or a['end_ms']>boundary:
                continue
            forward_gaps.append(dict(rank=rank,previous_forward=a['forward'],next_forward=b['forward'],
                                     start_ms=a['end_ms'],end_ms=b['start_ms'],duration_ms=b['start_ms']-a['end_ms'],
                                     idle_calls_delta=int(b['idle_calls'])-int(a['idle_calls'])))
    out.mkdir(parents=True,exist_ok=False)
    pb.save(out/'events.csv',list(rows[0]),rows)
    window_rows=[r for r in rows if r['window'] is not None]
    if window_rows:
        pb.save(out/'window_phases.csv',list(window_rows[0]),window_rows)
    if finishes:
        pb.save(out/'finish_samples.csv',list(finishes[0]),finishes)
    if chunks:
        pb.save(out/'route_chunks.csv',list(chunks[0]),chunks)
    pb.save(out/'rank_summary.csv',list(rank_rows[0]),rank_rows)
    if forward_gaps:
        pb.save(out/'forward_gaps.csv',list(forward_gaps[0]),forward_gaps)
    client_gap=[dict(first768_last_completion_ms=boundary,max_completion_gap_ms=gap,start_ms=lo,end_ms=hi,
                     inflight_at_midpoint=sum(a*1000<=(lo+hi)/2<b*1000 for a,b,*_ in events))]
    pb.save(out/'client_gap.csv',list(client_gap[0]),client_gap)
    (out/'provenance.md').write_text(
        '# C128 host-clock first-wave diagnostic\n\n'
        'Separate instrumented runtime and client, identical frozen stream. The client perf_counter_ns '
        'origin and eight server wall/monotonic clock anchors were checked. All exported times are milliseconds '
        'relative to the client measurement start. No extra CUDA synchronization was introduced. Tracing '
        'adds CPU logging and is limited to the first 160 scheduler forward calls; migration stage/install/commit '
        'intervals cover every actual commit. CPU-visible operation and inter-forward gaps can include GPU waits, '
        'collective waits or other work. Idle routine invocations are counted rather than inferred from log absence. '
        'Nested stage/install/commit intervals and scheduler calls can overlap; do not sum them as critical-path time. '
        'This is a diagnostic run; its observed throughput is excluded from comparisons. Raw logs stay private.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args();report(args.folder,args.out)
