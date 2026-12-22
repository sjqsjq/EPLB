"""CPU counterfactual on recorded first-layer operands using original rank rounding."""
import argparse
import csv
from pathlib import Path

import torch

if __package__:
    from . import run, v3_combine
else:
    import run, v3_combine


def virtual_sum(expert, weights, logical, slots):
    """Emulate native FP32 fused rank partials, BF16 round, rank-ordered sum."""
    group = logical // slots
    result = torch.zeros(expert.shape[0],expert.shape[2],dtype=torch.float32)
    for rank in range(8):
        partial = torch.zeros_like(result)
        for slot in range(expert.shape[1]):
            selected = torch.where((group[:,slot]==rank)[:,None],expert[:,slot],0)
            partial = (partial.double()+selected.double()*weights[:,slot,None].double()).float()
        result += partial.bfloat16().float()
    return result.bfloat16()


def audit(folder,model):
    if model=='v3':
        arms=('original','repeat','online','direct'); layer=3; shape=(8,32,7168)
        def stem(arm):return arm+'-512'
    else:
        arms=('original','repeat','direct'); layer=run.read(folder/'manifest.json')['layer'];shape=(8,32,6144)
        def stem(arm):return arm
    original_table=run.read(folder/f'{stem("original")}.0.json')['physical_to_logical_map'][layer]
    if original_table!=list(range(len(original_table))):
        raise ValueError('Expected original trivial layout')
    reference=None;rows=[]
    for arm in arms:
        def load(kind,rank):
            return torch.load(folder/f'{stem(arm)}.{rank}.{kind}.pt',map_location='cpu',weights_only=True)
        table=torch.tensor(run.read(folder/f'{stem(arm)}.0.json')['physical_to_logical_map'][layer])
        physical,_=load('route',0);logical=table[physical.long()]
        expert,gate,actual,_,_,checks=v3_combine.reconstruct(load,*shape)
        if checks['local_mismatch'] or checks['combine_mismatch']:
            raise ValueError('Recorded native reduction cannot be reproduced')
        emulated=virtual_sum(expert,gate,logical,shape[1])
        if reference is None:
            reference=(expert,gate,logical,actual)
        orig_expert,orig_gate,orig_route,orig_actual=reference
        if not (torch.equal(expert,orig_expert) and torch.equal(gate,orig_gate) and torch.equal(logical,orig_route)):
            raise ValueError('Recorded logical operands differ')
        rows.append(dict(model=model,layer=layer,layout=arm,elements=actual.numel(),
                         actual_diff_vs_original=int((actual!=orig_actual).sum()),
                         virtual_diff_vs_original=int((emulated!=orig_actual).sum()),
                         virtual_diff_vs_actual=int((emulated!=actual).sum())))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args();torch.set_num_threads(4)
    rows=audit(args.private/'v3-trace-03','v3')+audit(args.private/'glm53-combine-02','glm53')
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'summary.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    (args.out/'provenance.md').write_text(
        '# Original rank rounding CPU counterfactual\n\n'
        'Existing private V3 and GLM first-changing-layer operand traces were reused. Their original '
        'layouts are verified trivial maps, with unchanged logical routing, FP32 gates and unweighted '
        'BF16 expert outputs for the recorded probe. Actual native rank-partial reductions are '
        'revalidated before simulating per-original-logical-rank FP32 fused accumulation, BF16 partial '
        'rounding and rank-ordered final sum. The counterfactual keeps original rank grouping even '
        'when the experts have migrated. Only aggregate element mismatch counts are exported. '
        'This is first-layer CPU evidence; no new model serving run, full-network equivalence or '
        'performance conclusion follows from it. Raw operands remain private.\n')
