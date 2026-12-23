"""Eight-rank exact and max-rank timing comparison on actual captured physical router IDs."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
import torch.distributed as dist

from route_count import fused_count,original_count
from sglang.srt.managers.pb_oeplb.padding_work import PaddingWorkAccumulator


LAYERS=40
EXPERTS=384
TILE=128


def edges(device):
    cases=[('empty',torch.empty((0,6),dtype=torch.int32,device=device)),
           ('invalid_i32',torch.tensor([[-3,0,1,383,384,900],[1,1,2,-1,3,3]],dtype=torch.int32,device=device)),
           ('invalid_i64',torch.tensor([[-1,0,0,383,384,2]],dtype=torch.int64,device=device)),
           ('noncontiguous',torch.arange(60,device=device,dtype=torch.int32).reshape(6,10).t())]
    out=[]
    for name,ids in cases:
        initial=torch.arange(EXPERTS,dtype=torch.int64,device=device)
        a,b=initial.clone(),initial.clone()
        original_count(ids,a,EXPERTS)
        used=fused_count(ids,b,EXPERTS)
        difference=int((a!=b).sum())
        if difference or (name=='noncontiguous' and used):
            raise ValueError(f'Counter edge failed: {name}')
        out.append(dict(case=name,rows=ids.shape[0],dtype=str(ids.dtype),contiguous=ids.is_contiguous(),
                        fused_selected=used,raw_mismatches=difference))
    return out


def load_actual(raw,rank,device):
    local={int(p.name.split('-')[1]) for p in raw.glob(f'forward-*-rank-{rank}.pt')}
    available=[None]*8
    dist.all_gather_object(available,local)
    common=sorted(set.intersection(*available))
    if not common:
        raise ValueError('No common actual eight-rank sampled forward')
    data=[]
    for fid in common:
        value=torch.load(raw/f'forward-{fid}-rank-{rank}.pt',map_location='cpu',weights_only=True)
        if value['rank']!=rank or value['forward']!=fid or set(value['layers'])!=set(range(LAYERS)):
            raise ValueError('Actual sampled route capture is incomplete')
        layers={layer:ids.to(device) for layer,ids in value['layers'].items()}
        if any(ids.ndim!=2 or ids.shape[0]!=value['rows'] for ids in layers.values()):
            raise ValueError('Actual per-forward count differs across layers')
        data.append((fid,value['rows'],layers))
    return data


def accum(data,device,fused):
    template=torch.zeros((LAYERS,EXPERTS),device=device,dtype=torch.int64)
    counter=PaddingWorkAccumulator(template,TILE,replicated_routes=False,group=dist.group.WORLD,
                                   min_tokens=32,track_metadata=True)
    for _,rows,layers in data:
        for layer,ids in layers.items():
            (fused_count if fused else original_count)(ids,counter.current[layer],EXPERTS)
        counter.finish_forward(valid_tokens=rows)
    raw,padded=counter.flush_counts()
    metadata=counter.take_window_metadata()
    return raw,padded,metadata


def measure(data,device,rank):
    targets=torch.zeros((len(data),LAYERS,EXPERTS),device=device,dtype=torch.int64)
    expected=torch.zeros_like(targets)
    for f,(_,_,layers) in enumerate(data):
        for layer,ids in layers.items():
            original_count(ids,expected[f,layer],EXPERTS)
    counts={'fused':0,'fallback':0}
    for f,(_,_,layers) in enumerate(data):
        for layer,ids in layers.items():
            counts['fused' if fused_count(ids,targets[f,layer],EXPERTS) else 'fallback']+=1
    local_diff=int((targets!=expected).sum())
    if local_diff:
        raise ValueError('Actual local histogram differs')
    raw_a,padded_a,meta_a=accum(data,device,False)
    raw_b,padded_b,meta_b=accum(data,device,True)
    raw_diff=int((raw_a!=raw_b).sum());pad_diff=int((padded_a!=padded_b).sum())
    if raw_diff or pad_diff or meta_a!=meta_b:
        raise ValueError('Actual cross-rank raw or padded counts differ')
    samples=[]
    for iteration in range(7):
        modes=('original','fused') if iteration%2==0 else ('fused','original')
        for mode in modes:
            targets.zero_()
            dist.barrier()
            torch.cuda.synchronize()
            start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            host=time.perf_counter()
            start.record()
            for f,(_,_,layers) in enumerate(data):
                for layer,ids in layers.items():
                    (fused_count if mode=='fused' else original_count)(ids,targets[f,layer],EXPERTS)
            stop.record()
            torch.cuda.synchronize()
            elapsed=(time.perf_counter()-host)*1000
            differences=int((targets!=expected).sum())
            if differences:
                raise ValueError('Timed actual histogram differs')
            samples.append(dict(rank=rank,iteration=iteration,mode=mode,gpu_ms=start.elapsed_time(stop),host_ms=elapsed,mismatches=differences))
    return dict(rank=rank,actual_forwards=[x[0] for x in data],actual_rows=[x[1] for x in data],
                actual_ids=sum(ids.numel() for _,_,layers in data for ids in layers.values()),
                actual_layers=sum(len(layers) for _,_,layers in data),fused_calls=counts['fused'],fallback_calls=counts['fallback'],
                local_raw_mismatches=local_diff,global_raw_mismatches=raw_diff,global_padded_mismatches=pad_diff,
                global_raw_assignments=int(raw_a.sum()),global_padded_rows=int(padded_a.sum()),window_samples=meta_a[0],measurements=samples)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    rank=int(os.environ['RANK'])
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=device)
    if dist.get_world_size()!=8:
        raise ValueError('Requires actual eight ranks')
    data=load_actual(args.raw,rank,device)
    result=measure(data,device,rank)
    result['edge_cases']=edges(device)
    all_results=[None]*8
    dist.all_gather_object(all_results,result)
    if rank==0:
        args.out.mkdir(exist_ok=False,parents=True)
        (args.out/'ranks.json').write_text(json.dumps(all_results,indent=2)+'\n')
        for mode in ('original','fused'):
            values=[max(next(s['gpu_ms'] for s in r['measurements'] if s['mode']==mode and s['iteration']==i) for r in all_results) for i in range(7)]
            print(mode,'max-rank GPU median ms',median(values),flush=True)
    dist.destroy_process_group()
