"""Synthetic actual eight-rank Flash-shaped native DeepEP channel configuration screen."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import deep_ep
import torch
import torch.distributed as dist

CONFIGS={'default20':((20,6,256,6,128),(20,4,256,6,128)),
         'matched40':((40,6,128,6,128),(40,4,128,6,128)),
         'sm100_64':((64,12,80,6,128),(64,6,80,6,128))}


def case(buffer,configs,rank,world,n,pattern):
    local_n=n if pattern=='uniform' else (0,n//2,n,n,0,n,n//2,n)[rank]
    rows=torch.arange(local_n,device='cuda');slots=torch.arange(6,device='cuda')
    logical=(rows[:,None]*13+rank*17+slots[None,:]*53)%384
    if pattern=='skewed':
        # Some source rows concentrate on a few expert ranks; this is synthetic,
        # not derived from the formal model router or an independent calibration.
        logical=torch.where((rows[:,None]%4)==0,logical%96,logical)
    logical=logical.contiguous();weights=torch.ones((local_n,6),device='cuda',dtype=torch.float32)/6
    if not local_n:logical=logical.new_empty(logical.shape);weights=weights.new_empty(weights.shape)
    hidden=5120;x=torch.sin((rows[:,None]*hidden+torch.arange(hidden,device='cuda')[None,:])/31+rank/13).to(torch.bfloat16)
    def work(name):
        dc,cc=configs[name];per_rank,per_rdma,per_expert,mask,_=buffer.get_dispatch_layout(logical,384)
        rx,ids,rw,counts,handle,_=buffer.dispatch(x,topk_idx=logical,topk_weights=weights,num_tokens_per_rank=per_rank,
            num_tokens_per_rdma_rank=per_rdma,num_tokens_per_expert=per_expert,is_token_in_rank=mask,expert_alignment=128,config=dc)
        # The same received rows are combined for an exact communication check.
        # No expert GEMM is executed by this synthetic measurement.
        out=buffer.combine(rx,handle,config=cc)[0]
        return rx,ids,rw,counts,out
    reference=work('default20');results={}
    for name in configs:
        actual=work(name)
        results[name]=dict(received_elements_exact=torch.equal(reference[0],actual[0]),received_ids_exact=torch.equal(reference[1],actual[1]),
            received_weights_exact=torch.equal(reference[2],actual[2]),received_aligned_exact=reference[3]==actual[3],
            combined_elements_exact=torch.equal(reference[4],actual[4]),actual_received_tokens=actual[0].shape[0],actual_aligned_rows=sum(actual[3]))
    failed=torch.tensor([int(not all(all(r[k] for k in r if k.endswith('_exact')) for r in results.values()))],device='cuda');dist.all_reduce(failed)
    report=dict(rank=rank,pattern=pattern,nominal_rows=n,actual_source_rows=local_n,checks=results,measurements=[])
    if int(failed):return report
    for _ in range(2):
        for name in configs:work(name)
    for iteration in range(5):
        for name in (list(configs) if iteration%2==0 else list(reversed(configs))):
            dc,cc=configs[name];dist.barrier();torch.cuda.synchronize()
            start=torch.cuda.Event(enable_timing=True);mid=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
            host=time.perf_counter();start.record()
            per_rank,per_rdma,per_expert,mask,_=buffer.get_dispatch_layout(logical,384)
            rx,ids,rw,counts,handle,_=buffer.dispatch(x,topk_idx=logical,topk_weights=weights,num_tokens_per_rank=per_rank,
                num_tokens_per_rdma_rank=per_rdma,num_tokens_per_expert=per_expert,is_token_in_rank=mask,expert_alignment=128,config=dc)
            mid.record();out=buffer.combine(rx,handle,config=cc)[0];stop.record();torch.cuda.synchronize()
            report['measurements'].append(dict(mode=name,iteration=iteration,dispatch_gpu_ms=start.elapsed_time(mid),combine_gpu_ms=mid.elapsed_time(stop),
                total_gpu_ms=start.elapsed_time(stop),host_ms=1000*(time.perf_counter()-host),combined_exact=torch.equal(reference[4],out)))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    rank,world,device=(int(os.environ[k]) for k in ('RANK','WORLD_SIZE','LOCAL_RANK'))
    if world!=8:raise ValueError('Expected 8 ranks')
    torch.cuda.set_device(device);dist.init_process_group('nccl',device_id=torch.device('cuda',device))
    configs={name:tuple(deep_ep.Config(*c) for c in args_) for name,args_ in CONFIGS.items()}
    hints={name:max(c.get_nvl_buffer_size_hint(5120*2,world) for c in pair) for name,pair in configs.items()}
    buffer=deep_ep.Buffer(dist.group.WORLD,max(hints.values()),0,explicitly_destroy=True)
    try:
        if rank==0:
            args.out.mkdir(parents=True,exist_ok=True);(args.out/'manifest.json').write_text(json.dumps(dict(configs=CONFIGS,nvl_bytes_hints=hints,actual_allocated_nvl_bytes=max(hints.values()),hidden=5120,topk=6,experts=384,synthetic=True),indent=2)+'\n')
        for pattern,n in (('uniform',1024),('skewed',2048),('uniform',4096)):
            local=case(buffer,configs,rank,world,n,pattern);reports=[None]*world;dist.all_gather_object(reports,local)
            passed=all(len(r['measurements'])==15 and all(all(v[k] for k in v if k.endswith('_exact')) for v in r['checks'].values()) and all(t['combined_exact'] for t in r['measurements']) for r in reports)
            if rank==0:
                (args.out/f'{pattern}-{n}.json').write_text(json.dumps(reports,indent=2)+'\n');print(pattern,n,'native outputs exact',passed,flush=True)
            if not passed:raise ValueError('Native configuration output gate failed')
            dist.barrier()
    except BaseException:
        traceback.print_exc();raise
    else:
        buffer.destroy();dist.destroy_process_group()


if __name__=='__main__':main()
