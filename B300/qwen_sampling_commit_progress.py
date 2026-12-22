"""Describe cumulative completion leads following each real all-rank commit."""
import argparse
import bisect
import csv
from pathlib import Path

from qwen_sampling_second_commit import ARMS
from qwen_prover_book_report import check, export, run, save, timings


def report(private, results, out):
    series = {}; reference = None
    for arm in ARMS:
        folder = private/f'q235-prover-book-256-sampling-{arm.removeprefix("sampling-")}'
        path = folder/'runs/prefill-prover_book-01-aero'
        record = export.read_run(path/'done.json'); events = timings(path, record[0])
        actual = (run.read(folder/'manifest.json')['config'], record[1], [x[3] for x in events])
        if reference is None:
            reference = actual
        else:
            check(actual == reference, 'Source or ordered output mismatch')
        series[arm] = (sorted(x[1] for x in events), sorted(x[1] for x in events[4096:]), min(x[0] for x in events[4096:]))
    commits = list(csv.DictReader((results/'q235-route-sampling-256-01/commit_timing.csv').open()))
    rows = []
    for event in commits:
        arm = event['arm']; low = float(event['client_end_lower_s']); high = float(event['client_end_upper_s'])
        for other in ARMS:
            if other == arm:
                continue
            for scope in ('full', 'book_local'):
                ix = int(scope == 'book_local')
                if ix and event['phase'] != 'Book':
                    continue
                a,b = series[arm][ix],series[other][ix]
                lo,hi = bisect.bisect_right(a,low),bisect.bisect_right(a,high)
                subsequent = [float(e['client_end_lower_s']) for e in commits if e['arm']==arm and int(e['commit_index'])>int(event['commit_index'])]
                stop = bisect.bisect_right(a,min(subsequent)) if subsequent else len(a)
                start = hi+1; stop = min(stop,len(a),len(b))
                if ix:
                    shift=series[arm][2]-series[other][2]
                else:
                    shift=0
                positions = [(k,1000*(b[k-1]-a[k-1]+shift)) for k in range(start, stop+1)]
                leads = [v for _,v in positions]
                # Positive lead means the committing arm completed the kth request earlier.
                rows.append(dict(arm=arm,other=other,scope=scope,commit_index=event['commit_index'],window=event['window'],
                                 phase=event['phase'],commit_completed_lower=lo,commit_completed_upper=hi,
                                 first_definitely_after_k=start,last_definitely_before_next_k=stop,observed_positions=len(leads),
                                 first_lead_ms=leads[0] if leads else '',last_lead_ms=leads[-1] if leads else '',
                                 minimum_lead_ms=min(leads) if leads else '',maximum_lead_ms=max(leads) if leads else '',
                                 lead_increase_steps=sum(y>x for x,y in zip(leads,leads[1:])),
                                 lead_decrease_steps=sum(y<x for x,y in zip(leads,leads[1:])),
                                 absolute_gap_narrowed_steps=sum(abs(y)<abs(x) for x,y in zip(leads,leads[1:])),
                                 absolute_gap_widened_steps=sum(abs(y)>abs(x) for x,y in zip(leads,leads[1:])),
                                 absolute_gap_monotone_narrowing=(all(abs(y)<=abs(x) for x,y in zip(leads,leads[1:])) if len(leads)>1 else '')))
    out.mkdir(parents=True,exist_ok=False); save(out/'commit_progress.csv',list(rows[0]),rows)
    (out/'provenance.md').write_text('Three complete same-source C256 sampling arms with 8192 exact ordered outputs. Each actual commit is bounded by latest-rank server log seconds. The interval begins at the first kth completion definitely after the commit and ends at the last kth completion no later than the next commit lower bound. Uncertain completion positions are excluded; no observed positions is a gap. Lead is other kth completion minus committing-arm kth completion; Book-local subtracts each arm’s actual Book start. Count increases/decreases and absolute difference narrowing/widening are descriptive, with no causal attribution or interpolation.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('private',type=Path);parser.add_argument('results',type=Path);parser.add_argument('out',type=Path);a=parser.parse_args();report(a.private,a.results,a.out)
