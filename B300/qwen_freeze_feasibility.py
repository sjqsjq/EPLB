"""Check actual Prover terminal layout evidence before a freeze-at-switch pair."""
import argparse
import csv
from pathlib import Path

from qwen_prover_book_report import check, save


def read(path):
    with path.open() as fp:return list(csv.DictReader(fp))


def report(results,out):
    commits=read(results/'q235-book-transition-overlap-01/commits.csv')
    rows=[]
    for arm in ('round-trace','round-window-trace','round-window-prepare-control','round-window-prepare-8'):
        events=[r for r in commits if r['arm']==arm]
        prior=[r for r in events if float(r['all_rank_commit_end_rel_book_ms'])<0]
        later=[r for r in events if float(r['stage_start_rel_book_ms'])>=0]
        crossing=[r for r in events if float(r['stage_start_rel_book_ms'])<0<=float(r['all_rank_commit_end_rel_book_ms'])]
        profile=read(results/f'q235-prover-book-128-ipc-{arm}'/'profile.csv')
        check(prior and later,'Missing observed commit boundaries')
        terminal=[r for r in profile if r['window']==prior[-1]['window']]
        digests={r['layout_sha256'] for r in terminal}
        check(len(terminal)==8 and len(digests)==1 and '' not in digests,'Missing eight-rank terminal layout agreement')
        rows.append(dict(arm=arm,last_prover_commit_window=prior[-1]['window'],last_prover_commit_end_rel_book_ms=prior[-1]['all_rank_commit_end_rel_book_ms'],
                         last_prover_applied_layout_sha256=next(iter(digests)),crossing_transactions=len(crossing),
                         first_book_stage_window=later[0]['window'],first_book_stage_rel_book_ms=later[0]['stage_start_rel_book_ms'],book_pairs=sum(int(r['pairs']) for r in later)))
    out.mkdir(parents=True,exist_ok=False);save(out/'boundary.csv',list(rows[0]),rows)
    (out/'provenance.md').write_text('CPU-only comparison of all four actual C128 traced dual-domain services. Each last definitely completed Prover transaction has the same published layout digest on all eight ranks; no observed transaction spans the first Book submission. The four terminal digests differ, including the two audited same-source startup switch variants. Therefore the existing traces cannot provide a matched-layout freeze-versus-adapt causal comparison. The recorded terminal digest is not a direct sampled boundary map or reconstructable exact permutation. A new pair would require observing identical boundary map digests and no pending transaction on both arms, or a separately validated common warm placement protocol; neither has been established. Do not claim a causal comparison by pairing the existing different layouts. The authorised missing C256 same-source controls and C64 startup switch remain executable alternatives. No new GPU data.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.results,a.out)
