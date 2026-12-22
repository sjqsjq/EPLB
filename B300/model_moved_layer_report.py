"""Compare actual GLM moved-layer native operands and original-rank reconstruction."""
import argparse
import json
from pathlib import Path

import torch

from run import read, write


def load(arm,rank,kind):
    paths=list(arm.glob(f'moved-trace-9-*-{rank}-{kind}.pt'))
    if len(paths)!=1:raise ValueError(f'Expected one actual operand for rank {rank}, {kind}')
    return torch.load(paths[0],map_location='cpu',weights_only=True)


def compare_tensor(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return dict(elements=0,different=None,max_abs_difference=None,shape_equal=False)
    a=a.reshape(-1);b=b.reshape(-1);different=0;maximum=0.0
    for start in range(0,a.numel(),2**20):
        x,y=a[start:start+2**20],b[start:start+2**20]
        different+=int((x!=y).sum())
        if x.numel():maximum=max(maximum,float((x.float()-y.float()).abs().max()))
    return dict(elements=a.numel(),different=different,max_abs_difference=maximum,shape_equal=True)


def reconstruct(arm,origin,source):
    physical=source['physical'];gate=source['weights'];n,k=physical.shape;width=source['hidden'].shape[-1]
    slots=source['mapping'].numel()//8
    expected=torch.empty((n,k,width),dtype=torch.bfloat16);seen=torch.zeros((n,k),dtype=torch.int8)
    combined=torch.zeros((n,width),dtype=torch.float32);rank_inputs=[]
    for rank in range(8):
        raw=load(arm,rank,'local');mask=(physical>=0)&(physical//slots==rank);rows=mask.any(dim=1).nonzero().flatten()
        ids=torch.where(mask,physical%slots,-1)[rows]
        if not torch.equal(raw['ids'].long(),ids):raise ValueError(f'Actual dispatch membership or row order differs on rank {rank}')
        valid=raw['ids']>=0
        if not torch.equal(raw['weights'][valid],gate[rows][valid]):raise ValueError('Actual dispatched gate weights differ')
        if raw['active'].shape!=(int(valid.sum()),width) or raw['active'].dtype!=torch.bfloat16:
            raise ValueError('Missing actual unweighted expert operands')
        expected[mask]=raw['active'];seen+=mask
        if raw['partial'].shape!=(len(rows),width):raise ValueError('Actual native partial shape differs')
        combined[rows]+=raw['partial'].float();rank_inputs.append((rows,raw['partial']))
    if not torch.all(seen==1):raise ValueError('Actual routed slot coverage is not exactly once')
    native=load(arm,origin,'native-combined')
    return expected,native,combined.to(torch.bfloat16),rank_inputs


def first_activation(folder,other):
    from model_fixed_cohort import traces
    _,_,base,gb,fb=traces(folder/'reference');_,_,actual,gt,ft=traces(folder/other)
    key='trace-9'
    if key not in gb or gt.get(key)!=gb[key] or any(any(x is None for x in row) for row in gb[key]):
        raise ValueError('Actual whole-cohort global membership differs')
    rows=[]
    for rank in range(8):
        norm=lambda table,ids:{(ids.index(k[2]),k[3]):v for k,v in table.items() if k[:2]==(rank,key) and k[2] in ids}
        a,b=norm(base,fb[key]),norm(actual,ft[key]);diff=sorted(k for k in a.keys()&b.keys() if a[k][0]!=b[k][0])
        rows.append(dict(rank=rank,compared_layers=len(a.keys()&b.keys()),first_layer=diff[0][1] if diff else None))
    return rows


def compare(folder,out):
    torch.set_num_threads(8)
    ref=folder/'reference';aero=folder/'aero'
    plans=[read(aero/f'moved-plan-rank-{rank}.json') for rank in range(8)]
    if any(p!=plans[0] for p in plans):raise ValueError('Actual moved plan differs across ranks')
    plan=plans[0];origin=9%8
    sources=[load(ref,rank,'source') for rank in range(8)];actual_sources=[load(aero,rank,'source') for rank in range(8)]
    if any(src['hidden'].shape[0] for rank,src in enumerate(sources) if rank!=origin) or any(src['hidden'].shape[0] for rank,src in enumerate(actual_sources) if rank!=origin):
        raise ValueError('Expected actual complete pinned cohort on its single specified origin')
    a,b=sources[origin],actual_sources[origin];mapping=a['mapping'];changed=b['mapping']
    if not torch.equal(mapping,torch.arange(mapping.numel())):raise ValueError('Native reference original map is not identity')
    expected=mapping.clone();i,j=plan['slot_a'],plan['slot_b'];expected[i],expected[j]=mapping[j],mapping[i]
    if not torch.equal(changed,expected) or int(a['layer'])!=plan['layer'] or int(b['layer'])!=plan['layer']:
        raise ValueError('Actual moved layer/placement at cohort 9 differs from the real recorded plan')
    slot_hits=dict(slot_a=int((b['physical']==i).sum()),slot_b=int((b['physical']==j).sum()),
                   logical_a=int((b['logical']==plan['logical_a']).sum()),logical_b=int((b['logical']==plan['logical_b']).sum()))
    if slot_hits['slot_a']+slot_hits['slot_b']==0:raise ValueError('Actual moved slots were not hit by cohort 9')
    if slot_hits['slot_a']!=slot_hits['logical_b'] or slot_hits['slot_b']!=slot_hits['logical_a']:
        raise ValueError('Actual moved physical and logical route counts differ')
    comparisons={name:compare_tensor(a[name],b[name]) for name in ('hidden','logical','weights')}
    slots_a,native_a,cpu_a,parts_a=reconstruct(ref,origin,a)
    slots_b,native_b,cpu_b,parts_b=reconstruct(aero,origin,b)
    reconstructed=load(aero,origin,'reconstructed')
    comparisons.update(unweighted_expert_slots=compare_tensor(slots_a,slots_b),
                       transported_slots=compare_tensor(slots_b,reconstructed['slots']),
                       native_reference_rank_sum=compare_tensor(cpu_a,native_a),
                       moved_native_current_rank_sum=compare_tensor(cpu_b,native_b),
                       moved_native_current_vs_original=compare_tensor(native_b,native_a),
                       reconstruction_vs_native_original=compare_tensor(reconstructed['output'],native_a))
    partial_rows=[];sum_original=torch.zeros_like(native_a,dtype=torch.float32)
    for rank,(rows,partial) in enumerate(parts_a):
        original=load(aero,origin,f'original-partial-{rank}')
        if original.shape!=native_a.shape:raise ValueError('Actual source original-rank partial shape differs')
        observed=compare_tensor(partial,original[rows]);outside=torch.ones(original.shape[0],dtype=torch.bool);outside[rows]=False
        observed.update(rank=rank,source_rows=len(rows),outside_nonzero=int(torch.count_nonzero(original[outside])))
        partial_rows.append(observed);sum_original+=original.float()
    comparisons['reconstructed_actual_rank_sum']=compare_tensor(sum_original.to(torch.bfloat16),reconstructed['output'])
    top2=[];all_outputs={}
    for arm in ('identity','repeat','blocked','aero','reference'):
        all_outputs[arm]={r['index']:r for r in read(folder/arm/'outputs.json')}
        for i in (74,78):
            row=all_outputs[arm][i];top=row.get('top2_logprobs')
            if top is None or len(top)!=2:raise ValueError('Missing actual two-candidate log probabilities')
            top2.append(dict(arm=arm,index=i,top2_logprob_gap=top[0]-top[1],
                             output_matches_identity=row['output_sha256']==all_outputs['identity'][i]['output_sha256']))
    native_reference_matches=(all_outputs['identity'].keys()==all_outputs['reference'].keys() and
        all((all_outputs['identity'][i]['input_sha256'],all_outputs['identity'][i]['output_sha256'])==
            (r['input_sha256'],r['output_sha256']) for i,r in all_outputs['reference'].items()))
    required=('hidden','logical','weights','unweighted_expert_slots','transported_slots','native_reference_rank_sum',
              'moved_native_current_rank_sum','reconstruction_vs_native_original','reconstructed_actual_rank_sum')
    exact=native_reference_matches and all(comparisons[k]['different']==0 for k in required) and all(r['different']==0 and r['outside_nonzero']==0 for r in partial_rows)
    result=dict(model='glm53',scope='moved_layer_numerical_diagnostic',cohort=9,source_rank=origin,
                actual_plan=plan,actual_moved_slot_hits=slot_hits,source_tokens=a['physical'].shape[0],
                reproduced_native_moved_difference=bool(comparisons['moved_native_current_vs_original']['different']),native_reference_exact_identity=native_reference_matches,
                comparisons=comparisons,original_rank_partials=partial_rows,top2=top2,
                activation_first_difference=first_activation(folder,'aero'),reconstructed_exact_native=exact)
    write(out,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();print(json.dumps(compare(a.folder,a.out)))
