"""Screen one near-balanced V3 starting map on independent actual calibration only."""
import argparse, hashlib
from pathlib import Path
import numpy as np
from model_replay_costs import actual_counts
from replay_routes import compute_headroom
from model_formal_arm_report import write_csv
import run


def screen(root,out):
    private=(root/'private').resolve();counts,identity,_,meta=actual_counts(private/'v3-independent-calibration-01/prover','v3');work=((counts.sum(axis=1)+127)//128*128)
    layouts={'identity':identity};base=private/'v3-local079-prover-styles'
    for method in ('datafore','moetuner'):
        layouts[method]=np.asarray(run.read(base/f'{method}.json')['physical_to_logical_map'])[3:]
    rows=[];score={}
    for method,layout in layouts.items():
        values=[]
        for idx,(start,end) in enumerate(((0,16),(16,32),(32,33))):
            padded=work[start:end].sum(axis=0);stats=compute_headroom(np.take_along_axis(padded,layout,axis=1),8,128)
            rows.append(dict(method=method,window=idx,actual_forwards=end-start,normalized_headroom=stats.normalized,small_threshold=.05/8,below_threshold=bool(stats.normalized<.05/8),worst_ratio=float(stats.ratios.max())))
            if end-start==16:values.append(stats.normalized)
        score[method]=max(values)
    selected=min(('datafore','moetuner'),key=lambda a:score[a]);out.mkdir(exist_ok=False,parents=True);write_csv(out/'replay.csv',rows)
    chosen=dict(physical_to_logical_map=np.concatenate((np.tile(np.arange(256),(3,1)),layouts[selected])).tolist());target=private/'v3-local079-prover-styles'/'near.json';run.write(target,chosen)
    run.write(out/'selection.json',dict(selected=selected,actual_independent_native_forwards=len(counts),two_full_16_forward_windows=True,maximum_normalized_headroom=score[selected],small_threshold=.05/8,map_sha256=run.sha(target),checkpoint_model_revision=meta['model_revision'],actual_gpu_experiment=False))
    (out/'provenance.md').write_text('Uses only independently captured actual Prover calibration, not formal test requests. Candidate layouts were constructed from this calibration, so these are calibration replay scores, not held-out generalization evidence. Padded row alignment 128 is applied per actual forward before each window. Two complete 16-forward windows are available; no claim of entering QUIET from replay alone. The selected single layout is reserved for one actual adaptive end-to-end near-balanced counterfactual.\n')
    return selected,score

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(screen(a.root,a.out))
