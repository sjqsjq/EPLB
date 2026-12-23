"""Recover the committed affected-layer upper bound from a historical service log."""
import argparse
from pathlib import Path
import re

import engine
import run
from model_formal_arm_report import write_csv


def report(path, out):
    planned, issued, rows = {}, [], []
    ever_planned, ever_sparse = set(), set()
    for line in path.open(errors='replace'):
        rank=engine._RANK.search(line)
        if not rank or int(rank[1])!=0:
            continue
        if m:=re.search(r'\[AERO-LOCAL067\] window=(\d+).*planned_layers=([\d ]+)$',line.rstrip()):
            planned[int(m[1])]=set(map(int,m[2].split()))
        elif m:=engine._ISSUE.search(line):
            issued.append((int(m[1]),int(m[2])))
        elif m:=engine._COMMIT.search(line):
            window,pairs=issued.pop(0)
            if pairs!=int(m[1]) or window not in planned:
                raise ValueError('Historical plan and publication do not agree')
            ever_planned.update(planned[window])
            rows.append(dict(window=window,committed_pairs=pairs,cumulative_pairs=int(m[3]),
                 planned_layers=' '.join(map(str,sorted(planned[window]))),
                 cumulative_committed_layer_upper_bound=len(ever_planned),
                 previously_observed_sparse_layers=len(ever_sparse),
                 exact_postcommit_active_layers=''))
        elif m:=re.search(r'\[AERO-SPARSE-NATIVE\] layer=(\d+) mode=\w+ original handle active',line):
            ever_sparse.add(int(m[1]))
    if issued or not rows or len(rows)!=engine.audit(path,'aero')['commits']:
        raise ValueError('Incomplete historical committed sequence')
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'commit-history.csv',rows)
    run.write(out/'summary.json',dict(commits=len(rows),ever_sparse_layers=len(ever_sparse),
        cumulative_committed_layer_upper_bound=len(ever_planned),exact_active_history_available=False))
    (out/'provenance.md').write_text('Actual historical EP0 issue and commit records joined to the corresponding logged '
        'planned layer IDs. The original run logged transaction counts and planned layer IDs but neither '
        'individual physical swap endpoints nor published placement snapshots. The union of layers touched '
        'by committed plans is an upper bound on active cross-rank layers, assuming the trivial initial map. '
        'The first sparse-path marker records prior observed activation only. A later swap could restore '
        'all experts to their original ranks. Exact postcommit active counts therefore cannot be reconstructed '
        'from these files. The newer placement-history instrumentation retains actual snapshots at every publication.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    report(args.log,args.out)
