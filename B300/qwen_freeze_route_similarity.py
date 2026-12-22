"""Compare actual sampled logical counts from the frozen diagnostic offline."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from qwen_transition_baseline_audit import similarity


def report(routes, profile_path, out):
    profile=np.asarray(json.loads(profile_path.read_text())['logical_count'],dtype=np.float64)
    groups={'prover':[], 'book':[]}
    excluded=0
    for line in routes.open():
        row=json.loads(line)
        phase=row['phase']; count=np.asarray(row['logical_count'],dtype=np.int64)
        if count.shape!=(94,128) or (count<0).any() or row['samples']<=0 or not np.all(count.sum(axis=1)==count.sum(axis=1)[0]) or count.sum(axis=1)[0]%8:
            raise ValueError('Invalid live logical route window')
        if phase=='prover' and row['window']==1:
            excluded+=1
            continue
        groups['prover' if phase=='prover_tail' else phase].append((count,row['samples']))
    if excluded!=1 or any(not rows for rows in groups.values()):
        raise ValueError('Missing sampled Prover/Book windows or warmup exclusion')
    total={d:np.sum([c for c,n in rows],axis=0) for d,rows in groups.items()}
    output=[]
    for lhs,rhs in (('historical','prover'),('historical','book'),('prover','book')):
        mean,median,overlap=similarity(profile if lhs=='historical' else total[lhs],total[rhs])
        output.append(dict(left=lhs,right=rhs,mean_layer_cosine=mean,median_layer_cosine=median,mean_layer_top8_overlap=overlap))
    out.mkdir(parents=True,exist_ok=False)
    coverage=[dict(domain=d,windows=len(groups[d]),sampled_forwards=sum(n for c,n in groups[d]),logical_routed_tokens_per_layer=int(total[d][0].sum()//8)) for d in groups]
    for name,rows in (('profile_similarity.csv',output),('coverage.csv',coverage)):
        with (out/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)
    (out/'provenance.md').write_text('Offline comparison of actual sampled logical expert counts from the fixed-layout freeze diagnostic, using the same frozen 1024-token Prover and Book request stream. No extra service request or generated route is used. The first Prover window is excluded for possible server warmup contamination. Completed Book windows and the drained Prover tail are included; unsealed Book tail is unavailable. The windows are sampled by the observed adaptive cadence and do not represent every input token. Historical profile corpus identity remains unknown. Layer-mean/median cosine and top-eight overlap are descriptive associations. Raw logical count records stay private.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('routes',type=Path);p.add_argument('profile',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();report(a.routes,a.profile,a.out)
