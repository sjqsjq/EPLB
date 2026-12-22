"""Summarize verified same-source five-arm comparisons across concurrency."""
import argparse
import csv
from pathlib import Path

from qwen_prover_book_report import check, save


def read(path):
    with path.open() as fp:return list(csv.DictReader(fp))


def report(results,out,concurrencies):
    summary,pairs,capacities=[],[],[];sources=set()
    for c in concurrencies:
        folder=results/f'q235-route-baseline-{c}-01'
        group=read(folder/'summary.csv'); comparison=read(folder/'pairs.csv')
        check(len(group)==25 and len(comparison)==30,'Incomplete five-arm shared baseline report')
        sources.update(r['code_sha'] for r in group)
        check(all(r['requests']==r['matching_identity'] for r in group),'Output mismatch in verified report')
        summary.extend(dict(concurrency=c,**r) for r in group)
        pairs.extend(dict(concurrency=c,**r) for r in comparison)
        for label in ('identity','static','eplb','control','prepared'):
            if label in ('control','prepared'):
                name=f'q235-prover-book-{c}-ipc-round-late-prepare-'+('8' if label=='prepared' else 'control')
            else:name=f'q235-prover-book-{c}-post-kv-baselines-{label}'
            row=read(results/name/'kv.csv')[0]
            check(row['configured_concurrency']==str(c),'Capacity configuration differs')
            capacities.append(dict(concurrency=c,arm=label,kv_pool_min_tokens=row['min_kv_pool_tokens'],kv_pool_max_tokens=row['max_kv_pool_tokens']))
    check(len(sources)==1,'Runtime source revisions differ across concurrency')
    out.mkdir(parents=True,exist_ok=False)
    for file,data in [('summary.csv',summary),('pairs.csv',pairs),('capacity.csv',capacities)]:save(out/file,list(data[0]),data)
    (out/'provenance.md').write_text('Combined already independently verified five-arm source-matched reports at the listed concurrency settings. Each measured arm completed the same frozen 8192 dual-domain inputs and exact outputs, same code revision; the configured client concurrency differs by design. Native EPLB +16 and zero-redundancy AERO/Identity retain their actual logged KV capacities. Each arm is one independent normal-service run; all signed full/Prover/Book/first-768 contrasts remain, without treating differences in concurrency or realized sample plans as repeated trials.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('out',type=Path);p.add_argument('--concurrency',nargs='+',type=int,required=True);a=p.parse_args();report(a.results,a.out,a.concurrency)
