"""Compare actual single-domain client completion trajectories after each all-rank commit."""
import argparse
import bisect
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import client
import engine
import run


def actual_requests(folder):
    if not (folder/'summary.json').is_file() or not (folder/'requests.jsonl').is_file():return None
    summary=run.read(folder/'summary.json')
    if summary.get('completed')!=4096 or summary.get('errors')!=0:return None
    rows=list(map(json.loads,(folder/'requests.jsonl').open()))
    if len(rows)!=4096 or any(r.get('index')!=i or 'error' in r or 'output_sha256' not in r for i,r in enumerate(rows)):
        raise ValueError('Incomplete ordered client output')
    start=summary['start_unix_ns']/1e9;end=summary['end_unix_ns']/1e9
    if abs(end-start-summary['duration_s'])>.05:
        raise ValueError('Client wall and monotonic clocks differ')
    times=sorted(float(r['end_s']) for r in rows)
    if times[-1]>summary['duration_s']+.01:raise ValueError('Out-of-window completion')
    return summary,rows,times,start,end


def commit_bounds(path,start):
    ranks={r:[] for r in range(8)}
    for line in path.open(errors='replace'):
        rank=engine._RANK.search(line);commit=engine._COMMIT.search(line)
        if not rank or not commit:continue
        try:second=datetime.strptime(line[1:20],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()
        except ValueError:second=None
        ranks[int(rank[1])].append((int(commit[1]),int(commit[3]),second))
    order=[x[:2] for x in ranks[0]]
    if any([x[:2] for x in events]!=order for events in ranks.values()):
        raise ValueError('Incomplete matched all-rank commit order')
    result=[]
    for i,(pairs,cumulative) in enumerate(order):
        timestamps=[events[i][2] for events in ranks.values()]
        latest=max(timestamps)-start if all(x is not None for x in timestamps) else None
        result.append((i+1,pairs,cumulative,latest,latest+1 if latest is not None else None))
    return result


def report(folder,out):
    rows=[]
    for domain in ('prover','book'):
        aero=folder/f'{domain}-aero';base=actual_requests(aero)
        if base is None:continue
        summary,records,completion,start,end=base;events=commit_bounds(aero/'server.log',start)
        for arm in ('identity','repeat','static','eplb'):
            other=actual_requests(folder/f'{domain}-{arm}')
            if other is None:continue
            other_summary,expected,other_times,_,_=other
            if summary['workload_sha256']!=other_summary['workload_sha256']:
                raise ValueError('Unpaired frozen input')
            exact=client.agreement(records,expected)==1
            for i,(number,pairs,cumulative,lower,upper) in enumerate(events):
                next_lower=events[i+1][3] if i+1<len(events) else summary['duration_s']
                valid=lower is not None and upper is not None and next_lower is not None and upper>=0 and lower<=end-start
                if valid:
                    first=bisect.bisect_right(completion,max(0,upper))+1
                    last=min(len(completion),bisect.bisect_right(completion,next_lower))
                    lead=[1000*(other_times[k-1]-completion[k-1]) for k in range(first,last+1)]
                else:first=last=None;lead=[]
                rows.append(dict(domain=domain,baseline=arm,exact_ordered_outputs=exact,aero_client_gate_valid=bool(summary.get('valid')),baseline_client_gate_valid=bool(other_summary.get('valid')),commit=number,pairs=pairs,
                                 cumulative_pairs=cumulative,commit_lower_s=lower,commit_upper_s=upper,
                                 first_definitely_after_k=first,last_before_next_commit_k=last,observed_positions=len(lead),
                                 first_aero_lead_ms=lead[0] if lead else '',last_aero_lead_ms=lead[-1] if lead else '',
                                 minimum_lead_ms=min(lead) if lead else '',maximum_lead_ms=max(lead) if lead else '',
                                 absolute_gap_widening_steps=sum(abs(y)>abs(x) for x,y in zip(lead,lead[1:])),
                                 absolute_gap_narrowing_steps=sum(abs(y)<abs(x) for x,y in zip(lead,lead[1:])),
                                 absolute_gap_monotone_narrowing=all(abs(y)<=abs(x) for x,y in zip(lead,lead[1:])) if len(lead)>1 else ''))
    if not rows:return False
    with out.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return True


def fixed_report(folder,out):
    """Use only recorded actual clocked cohorts; older records remain explicit gaps."""
    def load(arm):
        path=folder/arm
        if not (path/'done.json').exists() or not (path/'client-clock.json').exists():return None
        records=run.read(path/'outputs.json')
        if not records or any('start_s' not in r or 'end_s' not in r for r in records):return None
        first=min(r['start_s'] for r in records)
        start=run.read(path/'client-clock.json')['origin_epoch_ns']/1e9+first
        completion=sorted(r['end_s']-first for r in records)
        return records,completion,start
    aero=load('aero');rows=[];gaps=[]
    if aero is None:
        return [],['aero: continuous actual client clock missing']
    records,completion,start=aero;events=commit_bounds(folder/'aero/server.log',start)
    for arm in ('identity','repeat','blocked'):
        other=load(arm)
        if other is None:
            gaps.append(f'{arm}: continuous actual client clock missing');continue
        expected,other_times,_=other
        if len(records)!=len(expected) or any((r['index'],r['input_sha256'])!=(e['index'],e['input_sha256']) for r,e in zip(records,expected)):
            gaps.append(f'{arm}: actual frozen inputs differ');continue
        exact=all(r['output_sha256']==e['output_sha256'] for r,e in zip(records,expected))
        for i,(number,pairs,cumulative,lower,upper) in enumerate(events):
            next_lower=events[i+1][3] if i+1<len(events) else completion[-1]
            valid=lower is not None and upper is not None and next_lower is not None and upper>=0 and lower<=completion[-1]
            if valid:
                first=bisect.bisect_right(completion,max(0,upper))+1
                last=min(len(completion),bisect.bisect_right(completion,next_lower))
                lead=[1000*(other_times[k-1]-completion[k-1]) for k in range(first,last+1)]
            else:first=last=None;lead=[]
            rows.append(dict(scope='fixed_cohort_diagnostic',baseline=arm,exact_ordered_outputs=exact,commit=number,pairs=pairs,
                             cumulative_pairs=cumulative,commit_lower_s=lower,commit_upper_s=upper,
                             first_definitely_after_k=first,last_before_next_commit_k=last,observed_positions=len(lead),
                             first_aero_lead_ms=lead[0] if lead else '',last_aero_lead_ms=lead[-1] if lead else '',
                             min_aero_lead_ms=min(lead) if lead else '',max_aero_lead_ms=max(lead) if lead else '',
                             absolute_gap_widening_steps=sum(abs(y)>abs(x) for x,y in zip(lead,lead[1:])),
                             absolute_gap_narrowing_steps=sum(abs(y)<abs(x) for x,y in zip(lead,lead[1:]))))
    if rows:
        with out.open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return rows,gaps


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.folder,a.out)
