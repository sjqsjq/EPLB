"""Audit the first 768 requests and available server timing evidence without GPU reruns."""
import argparse
from datetime import datetime, timezone
import re
import statistics
from pathlib import Path

if __package__:
    from . import qwen_prover_book_report as pb, qwen_gpu_telemetry as telemetry
else:
    import qwen_prover_book_report as pb
    import qwen_gpu_telemetry as telemetry

STAMP = re.compile(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)')
PREFILL = re.compile(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+).*?#running-req: (\d+), #queue-req: (\d+)')
MARKERS = {
    'ready': re.compile(r'The server is fired up and ready to roll!'),
    'deepgemm_precompile': re.compile(r'Entering DeepGEMM JIT Pre-Compile session'),
    'jit_compile': re.compile(r'Try DeepGEMM JIT Compiling|Compiling.*kernel',re.I),
    'graph_capture': re.compile(r'Captur(?:e|ed|ing).*CUDA graph|CUDA graph.*captur',re.I),
    'warmup': re.compile(r'DeepGEMM warmup|Required memory for warmup|Warmup finished',re.I),
}


def audit(paths, out):
    cohorts, rank_rows, markers, first_commits, gpu = [], [], [], [], []
    for path in paths:
        row = pb.export.read_run(path/'done.json')[0]
        pb.verify_service(path,row,concurrency=row['concurrency'])
        events = pb.timings(path,row)
        meta = pb.run.read(path/'summary.json')
        start, end = meta['start_unix_ns']/1e9, meta['end_unix_ns']/1e9
        pb.check(abs(end-start-row['duration_s']) <= .02, 'Client clock mismatch')
        name = path.parent.parent.name + '/' + row['method']
        first = events[:768]
        boundary = max(r[1] for r in first)
        completed = sorted(r[1] for r in events if r[1] <= boundary)
        gap, gap_start, gap_end = max((b-a,a,b) for a,b in zip(completed,completed[1:]))
        mid = (gap_start+gap_end)/2
        for n in (row['concurrency'], 768):
            phase = events[:n]
            ttft = sorted(r[2] for r in phase)
            cohorts.append(dict(arm=name,concurrency=row['concurrency'],requests=n,first_send_s=phase[0][0],
                                last_send_s=phase[-1][0],first_completion_s=min(r[1] for r in phase),
                                last_completion_s=max(r[1] for r in phase),mean_ttft_ms=statistics.mean(ttft),
                                p95_ttft_ms=ttft[(95*n+99)//100-1],p99_ttft_ms=ttft[(99*n+99)//100-1],
                                max_client_completion_gap_s=gap,max_gap_start_s=gap_start,max_gap_end_s=gap_end,
                                inflight_at_gap_midpoint=sum(a<=mid<b for a,b,*_ in events)))
        prefill = {r:[] for r in range(8)}
        http, commit_events = [], []
        marker_events = {kind:[] for kind in MARKERS}
        with (path/'server.log').open(errors='replace') as log:
            for line in log:
                stamp = STAMP.search(line)
                if not stamp:
                    continue
                t = datetime.strptime(stamp[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()-start
                rank = pb.engine._RANK.search(line)
                if 'POST /generate HTTP' in line:
                    http.append(t)
                for kind, pattern in MARKERS.items():
                    if pattern.search(line):
                        marker_events[kind].append(t)
                if rank and (m := PREFILL.search(line)) and t+1 >= 0 and t <= boundary:
                    prefill[int(rank[1])].append((t,*map(int,m.groups())))
                if rank and rank[1]=='0':
                    if m := pb.engine._ISSUE.search(line):
                        commit_events.append(('issue',t,int(m[1]),int(m[2])))
                    elif m := pb.engine._COMMIT.search(line):
                        commit_events.append(('commit',t,None,int(m[1])))
        aligned = len(http)>=len(events) and all(abs(t-r[0])<=1.1 for t,r in zip(http[-len(events):],events))
        for kind, values in marker_events.items():
            markers.append(dict(arm=name,marker=kind,clock_aligned=aligned,total=len(values),
                                before_measurement=sum(t+1<=0 for t in values),
                                boundary_uncertain=sum(t<0<t+1 for t in values),
                                during_first768=sum(0<=t<=boundary for t in values),
                                first_second_low_s=min(values,default=None),last_second_high_s=max(values)+1 if values else None))
        for rank, rows in prefill.items():
            rows.sort()
            rank_rows.append(dict(arm=name,rank=rank,clock_aligned=aligned,observed_batches=len(rows),
                                  first_second_low_s=rows[0][0] if rows else None,
                                  first_new_seq=rows[0][1] if rows else None,first_new_token=rows[0][2] if rows else None,
                                  first_running=rows[0][3] if rows else None,first_queue=rows[0][4] if rows else None,
                                  max_running=max((r[3] for r in rows),default=None),max_queue=max((r[4] for r in rows),default=None),
                                  max_prefill_log_second_gap=max((b[0]-a[0] for a,b in zip(rows,rows[1:])),default=None)))
        for event in ('issue','commit'):
            entry = next((r for r in commit_events if r[0]==event),None)
            if entry:
                _, t, window, pairs = entry
                first_commits.append(dict(arm=name,event=event,clock_aligned=aligned,window=window,pairs=pairs,
                                          second_low_s=t,second_high_s=t+1,
                                          sent_low=sum(r[0]<t for r in events),sent_high=sum(r[0]<t+1 for r in events),
                                          first768_possible_overlap=sum(a<t+1 and b>t for a,b,*_ in first)))
        samples = telemetry.summarize(path.parent.parent.parent/'gpu_samples.jsonl',meta['start_unix_ns'],
                                      meta['start_unix_ns']+int(boundary*1e9))
        gpu.extend(dict(arm=name,**r) for r in samples)
    out.mkdir(parents=True,exist_ok=False)
    for name, rows in (('cohorts',cohorts),('rank_prefill',rank_rows),('markers',markers),
                       ('first_commit',first_commits),('telemetry',gpu)):
        if rows:
            pb.save(out/f'{name}.csv',list(rows[0]),rows)
    (out/'README.md').write_text(
        '# First-wave timing evidence\n\n'
        'The original client clock provides precise submission/completion times for all 8192 requests. '
        'The first-concurrency and first-768 cohorts preserve their actual request latencies. '
        'The maximum completion gap uses all completions up to the last first-768 completion, '
        'with an in-flight count at its midpoint. This is a client-visible gap, and service thread state is unmeasured.\n\n'
        'Server timestamps are second-resolution intervals [low, high), compared against the client wall-clock '
        'anchor with HTTP-log consistency checks. Prefill log gaps and queue counts describe observed log events; '
        'gaps cannot establish that a worker was idle. The first migration issue/commit windows and possible '
        'overlap counts retain the one-second timestamp uncertainty. Known compilation/capture/warmup marker '
        'counts indicate only logged events. Absence does not exclude unlogged cold paths. '
        'NVML data are interval-aligned sparse samples when available. No new GPU measurement is performed.\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();audit(args.trials,args.out)
