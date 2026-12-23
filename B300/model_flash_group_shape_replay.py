"""Prepare a single chronological real-routing holdout forward for grouped-GEMM shape replay."""
import argparse
from pathlib import Path

import numpy as np

from model_formal_arm_report import write_csv
from model_replay_costs import FIT, actual_counts
import run


def prepare(root,out):
    private=(root/'private').resolve();capture=private/'v41flash-independent-calibration-01/prover'
    counts,identity,active,_=actual_counts(capture,'v41flash')
    frozen_path=private/'v41flash-static-fit-no-replica-01/frozen-fit-layout.json'
    frozen=np.asarray(run.read(frozen_path)['physical_to_logical_map'])
    if len(counts)<=FIT or identity.shape!=(40,384) or len(active)!=40 or not np.array_equal(np.sort(frozen,axis=1),identity):
        raise ValueError('Actual holdout or frozen one-copy geometry missing')
    # First chronological holdout forward, selected before inspecting GPU timings.
    raw=counts[FIT].sum(axis=0);alignment=128;aligned=((raw+alignment-1)//alignment)*alignment
    shapes={};rows=[]
    for mode,placement in (('identity',identity),('static',frozen)):
        rank_rows=np.take_along_axis(aligned,placement,axis=1).reshape(40,8,48)
        if not np.array_equal(rank_rows.sum(axis=(1,2)),aligned.sum(axis=1)):
            raise ValueError('Frozen one-copy aligned total differs')
        shapes[mode]=rank_rows.tolist()
        for layer in range(40):
            for rank in range(8):
                group=rank_rows[layer,rank];rows.append(dict(mode=mode,physical_layer=layer,rank=rank,actual_aligned_rows=int(group.sum()),
                    active_experts=int((group>0).sum()),max_aligned_expert_rows=int(group.max()),actual_alignment=alignment))
    folder=private/'v41flash-group-shape-replay-01';folder.mkdir(exist_ok=False)
    proof=dict(actual_capture_sha256=run.sha(capture/'routes.jsonl'),actual_frozen_map_sha256=run.sha(frozen_path),
        actual_holdout_forward_ordinal=FIT,actual_global_forward_count=len(counts),model='v41flash',hidden=5120,intermediate=2304,
        local_experts=48,actual_alignment=128,source='independent actual native raw counts, simulated frozen map')
    run.write(folder/'shapes.json',dict(proof=proof,shapes=shapes));out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'rank-shapes.csv',rows);run.write(out/'manifest.json',proof)
    (out/'provenance.md').write_text('First chronological holdout forward from existing independent exact eight-origin native Flash recorder. '
        'Globally sum real raw expert counts, then apply alignment128 and the prior frozen single-copy permutation. '
        'Each local group contains the actual 48 expert row counts under identity or the simulated frozen map; raw per-expert '
        'shapes remain private. This is shape preparation for a potential grouped-GEMM operator replay, without GPU timing or online migration.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.root,a.out)
