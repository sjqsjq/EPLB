"""Bound source membership in the first Book-commit window from actual logs."""
import argparse
import csv
from datetime import datetime,timezone
from pathlib import Path
import re

from qwen_prover_book_report import check, run, export, timings, save

ARMS=('prepared','fixed16','fixed32','fixed64')


def report(private,results,out,group='fixed'):
    commits=list(csv.DictReader((results/f'q235-route-{group}-256-01/commit_timing.csv').open()))
    rows=[];searches=[]
    arms=ARMS if group=='fixed' else ('sampling-control','quiet1','recover16')
    for arm in arms:
        label='q235-prover-book-256-ipc-round-late-prepare-8' if arm=='prepared' else (f'q235-prover-book-256-sampling-{arm.removeprefix("sampling-")}' if group=='sampling' else f'q235-prover-book-256-{arm}')
        method='aero' if arm=='prepared' or group=='sampling' else arm
        path=private/label/'runs'/f'prefill-prover_book-01-{method}'
        row=export.read_run(path/'done.json')[0];events=timings(path,row)
        origin=run.read(path/'summary.json')['start_unix_ns']/1e9;book=events[4096][0];drain=max(e[1] for e in events[:4096])
        check(drain<=book,'Undrained workload')
        windows=[dict(zip(export.WINDOW_FIELDS,x)) for x in export.window_rows(path,row)]
        starts={};offset=0;state='TRACK'
        for w in windows:
            size=int(arm.removeprefix('fixed')) if arm.startswith('fixed') else 8 if state=='RECOVER' and arm!='recover16' else 16
            interval=4 if state=='QUIET' and arm!='quiet1' and not arm.startswith('fixed') else 1
            slots=[i for i in range(size) if (offset+i)%interval==((offset+i)//interval)%interval]
            starts[w['window']]=(offset,size,interval,slots,state)
            offset+=size;state=w['next_state']
            if w['steps']:
                searches.append(dict(arm=arm,window=w['window'],steps=w['steps'],checks=w['checks'],planned_pairs=w['planned_pairs']))
        first=next(r for r in commits if r['arm']==arm and r['phase']=='Book');index=int(first['window'])
        before,indexed=starts[index],windows[index-1]
        check(index>1 and indexed['window']==index,'Unexpected first Book window')
        lines=(path/'server.log').read_text(errors='replace').splitlines()
        def find(w):
            matches=[i for i,l in enumerate(lines) if ' EP0]' in l and f'[AERO] window={w} ' in l]
            check(len(matches)==1,'Missing unique EP0 window evaluation')
            return matches[0]
        lo,hi=find(index-1),find(index)
        prefill=[]
        for line in lines[lo+1:hi]:
            if ' EP0]' in line and 'Prefill batch,' in line:
                stamp=datetime.strptime(line[1:20],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()-origin
                prefill.append(stamp)
        old=sum(t+1<=book for t in prefill);new=sum(t>=book for t in prefill)
        _,size,interval,slots,state=before
        check(old+new<=size and indexed['samples']<=len(slots),'Local prefill or sample count exceeds schedule')
        # Each rank-0 local prefill log corresponds to a global forward, but
        # idle rank-0 forwards can be absent. Timestamp bounds only establish
        # a prefix of Prover forwards and a suffix of Book forwards.
        old_slots=sum(j<old for j in slots);new_slots=sum(j>=size-new for j in slots)
        actual=indexed['samples'];book_min=max(0,actual-(len(slots)-new_slots));book_max=min(actual,len(slots)-old_slots)
        rows.append(dict(arm=arm,window=index,prior_state=state,forward_id_start=before[0],window_forwards=size,
                         sampling_interval=interval,scheduled_sample_slots=' '.join(map(str,slots)),actual_nonempty_samples=actual,
                         local_prefill_logs=len(prefill),definite_prover_prefill_lower=old,definite_book_prefill_lower=new,
                         book_samples_lower=book_min,book_samples_upper=book_max,
                         prover_samples_lower=actual-book_max,prover_samples_upper=actual-book_min,
                         observed_window_peak_ratio=indexed['worst_padded_ratio'],
                         observed_next_window_peak_ratio=windows[index]['worst_padded_ratio'] if index<len(windows) else None))
    if group=='fixed':
        check(len(searches)==63 and all(r['steps']==300 for r in searches),'Unexpected search count or stopping budget')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'summary.csv',list(rows[0]),rows);save(out/'planning.csv',list(searches[0]),searches)
    (out/'provenance.md').write_text('CPU bounds on first full Book commit window source membership, using actual C256 '+('prepared/fixed' if group=='fixed' else 'same-overlay sampling/cadence control')+' server logs and measured client drain. The controller increments a global forward counter each forward, fixed cadence or adaptive window sizes are reconstructed from verified state sequence, and the rotating sampling selection is derived from the actual pinned source. EP0 prefill logs in each window establish a lower bound on earlier or later globally synchronized forwards: those with a whole-second timestamp strictly preceding first Book send are Prover, those in a later whole second are Book. Idle-rank forwards are not necessarily logged. The same frozen client stream drains all Prover completions before Book submission. These are conservative sample-count bounds rather than an exact row-level route trace. Actual next-window padded peak ratios are directly from logged windows. '+('All 63 searched windows exhaust 300 planner steps; no inference of early tolerance stopping.' if group=='fixed' else f'{sum(r["steps"]==300 for r in searches)}/{len(searches)} searched windows exhaust 300 planner steps.')+' The normal-service logs do not save per-forward expert histograms, per-window padded matrices or full placement permutations. The counterfactual 0/1/2-block transition replay cannot be reconstructed with identical start, budget and next-window work. No GPU rerun was introduced. The previous short Prover captured tolerance and shared-budget audits remain separate.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('results',type=Path);p.add_argument('out',type=Path);p.add_argument('--group',choices=('fixed','sampling'),default='fixed');a=p.parse_args();report(a.private,a.results,a.out,a.group)
