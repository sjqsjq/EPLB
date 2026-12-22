"""Audit mutually exclusive 256-request TTFT cohorts and migration log bounds."""
import argparse
import csv
import math
import statistics
from pathlib import Path

if __package__:
    from . import export, qwen_prover_book_report as pb, qwen_prover_book_tail as tail, engine
else:
    import export, qwen_prover_book_report as pb, qwen_prover_book_tail as tail, engine


def reads(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def pctl(values, p):
    return sorted(values)[math.ceil(p * len(values) / 100)-1]


def audit(folder, archived, tails, *, concurrency=128):
    recovered = tail.summarize(folder, archived, concurrency=concurrency)
    published = {(r['method'], r['domain']): r for r in reads(tails / 'summary.csv')}
    for row in recovered:
        control = published[row['method'], row['domain']]
        for field in ('mean_ttft_ms', 'p50_ttft_ms', 'p90_ttft_ms', 'p95_ttft_ms', 'p99_ttft_ms'):
            pb.check(math.isclose(row[field], float(control[field]), rel_tol=1e-10, abs_tol=1e-8),
                     'Published tail summary disagreement')
    rows = []
    aero = []
    for method in pb.METHODS:
        path = folder / 'runs' / f'prefill-prover_book-01-{method}'
        record = export.read_run(path / 'done.json')
        row = record[0]
        events = pb.timings(path, row)
        full_p99 = float(published[method, 'full']['p99_ttft_ms'])
        for phase, domain in enumerate(('prover', 'book')):
            own = float(published[method, domain]['p99_ttft_ms'])
            static = float(published['static', domain]['p99_ttft_ms'])
            for i in range(16):
                a = phase*4096+i*256
                values = [r[2] for r in events[a:a+256]]
                pb.check(len(values) == 256, 'Incomplete cohort')
                rows.append(dict(method=method, domain=domain, cohort=i+1, first_request=a+1,
                    last_request=a+256, requests=len(values), median_ttft_ms=statistics.median(values),
                    p50_nearest_rank_ms=pctl(values, 50), p99_ttft_ms=pctl(values, 99),
                    max_ttft_ms=max(values), method_full_p99_ms=full_p99,
                    count_above_method_full_p99=sum(v>full_p99 for v in values),
                    method_domain_p99_ms=own, count_above_method_domain_p99=sum(v>own for v in values),
                    static_domain_p99_ms=static, count_above_static_domain_p99=sum(v>static for v in values),
                    pct_above_static_domain_p99=100*sum(v>static for v in values)/len(values)))
        method_rows = [r for r in rows if r['method']==method]
        pb.check(sum(r['requests'] for r in method_rows)==8192 and
                 sum(r['count_above_method_full_p99'] for r in method_rows)==sum(e[2]>full_p99 for e in events),
                 'Cohorts did not partition full run')
        for phase, domain in enumerate(('prover', 'book')):
            local = events[phase*4096:(phase+1)*4096]
            control = float(published[method, domain]['p99_ttft_ms'])
            pb.check(sum(r['count_above_method_domain_p99'] for r in method_rows if r['domain']==domain)==
                     sum(e[2]>control for e in local), 'Domain tail count mismatch')
        if method == 'aero':
            fresh=pb.timeline(path,events,row)
            old=reads(archived/'events.csv')
            pb.check(len(fresh)==len(old) and all({k:str(v) if v is not None else '' for k,v in a.items()}==b
                     for a,b in zip(fresh,old)), 'Event bounds disagree with archived events')
            issued=[]
            for line in (path/'server.log').open(errors='replace'):
                rank=engine._RANK.search(line)
                if not rank or rank[1]!='0':
                    continue
                if m:=engine._ISSUE.search(line):
                    issued.append((int(m[1]),int(m[2])))
                if m:=engine._COMMIT.search(line):
                    window,pairs=issued[len(aero)]
                    pb.check(pairs==int(m[1]),'Issue/commit pair mismatch')
                    bounds={r['event']:r for r in fresh if r['window']==window and r['event'] in ('issue','commit')}
                    pb.check(len(bounds)==2,'Missing issue/commit bounds')
                    aero.append(dict(window=window,pairs=pairs,host_stage_commit_ms=float(m[2]),
                         issue_sent_low=bounds['issue']['sent_low'],issue_sent_high=bounds['issue']['sent_high'],
                         commit_sent_low=bounds['commit']['sent_low'],commit_sent_high=bounds['commit']['sent_high']))
            pb.check(len(aero)==len(issued)==row['commits'] and
                     math.isclose(sum(r['host_stage_commit_ms'] for r in aero),row['host_ms'],abs_tol=.11),
                     'Host time disagrees with whole-log audit')
    pb.check(len(rows)==128, 'Incomplete cohort table')
    return rows,aero


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('archived',type=Path)
    p.add_argument('tails',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument("--concurrency",type=int,default=128)
    a=p.parse_args()
    rows,events=audit(a.folder,a.archived,a.tails,concurrency=a.concurrency)
    a.out.mkdir(parents=True,exist_ok=False)
    pb.save(a.out/'summary.csv',list(rows[0]),rows)
    pb.save(a.out/'events.csv',list(events[0]),events)
    for domain in ('prover','book'):
        cohort=[r for r in rows if r['method']=='aero' and r['domain']==domain]
        print(domain,'domain tail counts',[(r['cohort'],r['count_above_method_domain_p99']) for r in cohort],
              'max latency cohort',max(cohort,key=lambda r:r['max_ttft_ms'])['cohort'])
    print('commits',len(events),'total host time ms',sum(r['host_stage_commit_ms'] for r in events))
