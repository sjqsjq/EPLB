"""Pair actual targeted cohorts, top-two gaps, route counts and output gates for V3 few-cross controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from model_formal_arm_report import write_csv
from model_replay_costs import actual_counts
from model_v3_few_cross_control import paths,records,assess
import run


def report(root,out,left='native',right='original-rank'):
    _,prior,folder=paths(root);native=folder/left;original=folder/right
    if left==right:raise ValueError('Distinct actual arms required')
    left_key=left.replace('-','_');right_key=right.replace('-','_')
    if not assess(root,left) or not assess(root,right):raise ValueError('Both actual structural gates are required')
    reference=records(prior/'prover-identity');a=records(native);b=records(original)
    if len(a)!=4096 or len(b)!=4096 or any((x['index'],x['input_sha256'])!=(y['index'],y['input_sha256']) for x,y in zip(a,b)):
        raise ValueError('Incomplete or differing actual formal input identities')
    old_gate=run.read(native/'gate.json');new_gate=run.read(original/'gate.json')
    summary=[dict(arm=left,**old_gate),dict(arm=right,**new_gate)]
    ac=run.read(native/'capture/requests.json');bc=run.read(original/'capture/requests.json')
    ga=run.read(native/'capture/actual-cohort-membership.json');gb=run.read(original/'capture/actual-cohort-membership.json')
    if len(ac)!=len(bc) or len(ac)!=80 or len(ga)!=10 or len(gb)!=10:raise ValueError('Incomplete actual targeted cohort evidence')
    matching={x['group']:x==y for x,y in zip(ga,gb)}
    target=[]
    for x,y in zip(ac,bc):
        if (x['group'],x['index'],x['input_sha256'],x['target'])!=(y['group'],y['index'],y['input_sha256'],y['target']):raise ValueError('Actual paired targeted identities differ')
        ref=reference[x['index']]['output_sha256'];target.append(dict(group=x['group'],index=x['index'],target=x['target'],actual_same_global_membership=matching[x['group']],
            **{f'{left_key}_exact_to_old':x['output_sha256']==ref,f'{right_key}_exact_to_old':y['output_sha256']==ref},
            pair_exact=x['output_sha256']==y['output_sha256'],**{f'{left_key}_top2_gap':x['top2_gap'],f'{right_key}_top2_gap':y['top2_gap']}))
    ca,ma,_,_=actual_counts(native/'capture','v3');cb,mb,_,_=actual_counts(original/'capture','v3')
    if not np.array_equal(ma,mb):raise ValueError('Actual captured maps differ')
    cohort_for_forward=[x['group'] for x in ga for _ in x['actual_steps']]
    if len(cohort_for_forward)!=len(ca) or len(ca)!=len(cb):raise ValueError('Actual capture step count and recorded membership differ')
    layers=[];selected={p['physical_layer'] for p in run.read(folder/'manifest.json')['selected_independent_fit_pairs']}
    for f,g in enumerate(cohort_for_forward):
        if not matching[g]:continue
        for l in range(58):
            x=ca[f,:,l,:];y=cb[f,:,l,:]
            layers.append(dict(forward_ordinal=f,group=g,physical_layer=l+3,cross_rank_pair_layer=l+3 in selected,
                actual_per_origin_logical_counts_exact=bool(np.array_equal(x,y)),actual_global_logical_counts_exact=bool(np.array_equal(x.sum(axis=0),y.sum(axis=0))),
                actual_count_l1_difference=int(np.abs(x-y).sum())))
    differences=[dict(index=i,**{f'{left_key}_matches_identity':x['output_sha256']==r['output_sha256'],
        f'{right_key}_matches_identity':y['output_sha256']==r['output_sha256']},pair_matches=x['output_sha256']==y['output_sha256']) for i,(r,x,y) in enumerate(zip(reference,a,b)) if x['output_sha256']!=r['output_sha256'] or y['output_sha256']!=r['output_sha256']]
    out.mkdir(parents=True,exist_ok=False);fields=sorted({k for r in summary for k in r});write_csv(out/'formal-gates.csv',[{k:r.get(k) for k in fields} for r in summary])
    write_csv(out/'target-pairs.csv',target);write_csv(out/'actual-route-count-pairs.csv',layers);write_csv(out/'formal-mismatch-positions.csv',differences)
    first=[]
    for f in sorted({r['forward_ordinal'] for r in layers}):
        matching_layers=[r for r in layers if r['forward_ordinal']==f]
        first_difference=next((r['physical_layer'] for r in matching_layers if not r['actual_per_origin_logical_counts_exact']),None)
        first.append(dict(forward_ordinal=f,group=matching_layers[0]['group'],actual_first_per_origin_count_difference_layer=first_difference))
    write_csv(out/'first-route-count-divergence.csv',first)
    write_csv(out/'summary.csv',[dict(actual_membership_matched_groups=sum(matching.values()),actual_total_groups=len(matching),
        actual_target_pairs_exact=sum(r['pair_exact'] for r in target if r['target']),actual_neighbor_pairs_exact=sum(r['pair_exact'] for r in target if not r['target']),
        **{f'{left_key}_target_matches_identity':sum(r[f'{left_key}_exact_to_old'] for r in target if r['target']),
        f'{right_key}_target_matches_identity':sum(r[f'{right_key}_exact_to_old'] for r in target if r['target'])},
        actual_matched_forward_layer_cells=len(layers),actual_exact_per_origin_layer_cells=sum(r['actual_per_origin_logical_counts_exact'] for r in layers),
        actual_exact_global_layer_cells=sum(r['actual_global_logical_counts_exact'] for r in layers),actual_cross_layer_cells=sum(r['cross_rank_pair_layer'] for r in layers),
        actual_cross_per_origin_exact_cells=sum(r['cross_rank_pair_layer'] and r['actual_per_origin_logical_counts_exact'] for r in layers),
        actual_formal_pair_exact=sum(x['output_sha256']==y['output_sha256'] for x,y in zip(a,b)))])
    (out/'provenance.md').write_text('Actual two same-map static V3 arms with four selected cross-rank swaps. The formal 4096 request stream '
        'is retained in full. Targeted 10×8 pinned cohorts were measured outside timing; actual per-rank input-token digest and '
        'chunk membership sequences must match before counting a paired route cell. Top-two gaps are actual output logprob differences, '
        'not evidence of the causal source of divergent outputs. Actual native recorder counts are converted through the verified '
        'same physical map to compare per-origin and global logical counts. No raw tokens, input or output hashes are published. '
        'This is a static diagnostic with zero online updates.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--left',choices=('native','original-rank','sparse'),default='native');p.add_argument('--right',choices=('native','original-rank','sparse'),default='original-rank');a=p.parse_args();report(a.root,a.out,a.left,a.right)
