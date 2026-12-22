"""Audit V3 Prover sustained service cost using actual ordered client and server logs."""
import argparse
import bisect
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from model_commit_progress import commit_bounds
import engine
import run


def save(path,rows):
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def report(folder,out):
    arms={}
    for arm in ('identity','repeat','aero'):
        path=folder/f'prover-{arm}';summary=run.read(path/'summary.json');records=list(map(json.loads,(path/'requests.jsonl').open()))
        if len(records)!=4096 or summary['completed']!=4096 or not summary['valid'] or any(r['index']!=i for i,r in enumerate(records)):
            raise ValueError('Missing actual full formal arm')
        times=sorted(r['end_s'] for r in records);last_send=max(r['start_s'] for r in records)
        arms[arm]=(summary,records,times,last_send,bisect.bisect_right(times,last_send))
    a=arms['aero'];base=arms['identity']
    if any(any(r['input_sha256']!=base[1][i]['input_sha256'] for i,r in enumerate(data[1])) for data in arms.values()):
        raise ValueError('Actual ordered input differs')
    commits=commit_bounds(folder/'prover-aero/server.log',a[0]['start_unix_ns']/1e9)
    if not commits or commits[-1][4] is None:raise ValueError('Actual last all-rank commit time unavailable')
    first=bisect.bisect_right(a[2],commits[-1][4])+1;progress=[]
    for other in ('identity','repeat'):
        b=arms[other];bound_low=min(a[4],b[4]);bound_high=max(a[4],b[4])
        intervals=[('all_post_last_commit',first,4096),('both_pre_drain',first,bound_low),
                   ('mixed_drain_boundary',max(first,bound_low+1),bound_high),('both_draining',max(first,bound_high+1),4096)]
        for scope,lo,hi in intervals:
            if lo>hi:continue
            x=a[2][lo-1:hi];y=b[2][lo-1:hi];lead=[1000*(v-u) for u,v in zip(x,y)]
            progress.append(dict(baseline=other,scope=scope,first_k=lo,last_k=hi,positions=len(lead),
                                 aero_last_send_s=a[3],baseline_last_send_s=b[3],aero_completions_at_last_send=a[4],baseline_completions_at_last_send=b[4],
                                 first_aero_lead_ms=lead[0],last_aero_lead_ms=lead[-1],added_aero_lag_ms=lead[0]-lead[-1],
                                 actual_aero_elapsed_s=x[-1]-x[0],actual_baseline_elapsed_s=y[-1]-y[0],
                                 actual_aero_interval_req_s=(hi-lo)/(x[-1]-x[0]) if x[-1]>x[0] else '',
                                 actual_baseline_interval_req_s=(hi-lo)/(y[-1]-y[0]) if y[-1]>y[0] else ''))
    context=[];index=4083
    for arm,(summary,records,times,last_send,k) in arms.items():
        row=records[index];origin=summary['start_unix_ns']/1e9;start=origin+row['start_s'];end=origin+row['end_s'];stats={r:[] for r in range(8)}
        for line in (folder/f'prover-{arm}/server.log').open(errors='replace'):
            if (rank:=engine._RANK.search(line)) and (m:=re.search(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+)',line)):
                try:t=datetime.strptime(line[1:20],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()
                except ValueError:continue
                if t+1>=start and t<=end:stats[int(rank[1])].append((int(m[1]),int(m[2])))
        for rank,events in stats.items():
            context.append(dict(arm=arm,index=index,rank=rank,actual_start_s=row['start_s'],actual_end_s=row['end_s'],
                                ttft_ms=row['ttft_ms'],output_matches_native=row['output_sha256']==base[1][index]['output_sha256'],
                                overlapping_timestamp_prefill_logs=len(events),sequences_in_candidate_logs=sum(v[0] for v in events),
                                tokens_in_candidate_logs=sum(v[1] for v in events),actual_request_batch_membership_available=False))
    source=folder/'prover-aero';markers={r:set() for r in range(8)}
    for line in (source/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line);m=re.search(r'\[AERO-NATIVE-RANK\] layer=(\d+)',line)
        if rank and m:markers[int(rank[1])].add(int(m[1]))
    layout=[dict(rank=r,unique_reconstruction_path_markers=len(markers[r]),actual_per_forward_cross_rank_changed_layers='',
                 numerical_path_markers_are_per_forward=False,reason='First-use layer marker only; actual committed layer map per forward was not retained') for r in range(8)]
    out.mkdir(parents=True,exist_ok=False);save(out/'post_commit_progress.csv',progress);save(out/'request4083_candidate_batches.csv',context);save(out/'layout_evidence.csv',layout)
    (out/'provenance.md').write_text('Actual formal V3 Prover client timing from complete native Identity, reconstructed no-migration Repeat, and real reconstructed AERO (4095/4096 native-equivalent outputs). Latest all-rank commit second bounds define the first definitely subsequent sorted completion. Drain begins at each arm’s actual last request send, and the common pre-drain, mixed, and common drain ranges are counted without extrapolation. The observed widening of cumulative completion time is descriptive. Server prefill log seconds overlapping the actual request 4083 interval show possible local batches only; no request-to-rank/batch mapping was recorded in formal timing. The full live per-layer placement sequence is absent. The path log markers are first-use indicators, so they cannot measure how many moved layers used the multi-combine path in each forward. Source execution has one native combine on unchanged rank ownership versus eight top-k slot combines and eight native partial gathers on reconstructed moved layers. Raw inputs and outputs remain private.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.folder,a.out)
