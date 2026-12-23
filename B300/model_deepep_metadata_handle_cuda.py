"""Actual eight-rank comparison against all six native DeepEP intranode handle tensors."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import deep_ep
import torch
import torch.distributed as dist

from deepep_metadata_handle import construct_handle


def case(buffer, rank, world, pattern, n, channels, diagnostic_only=False):
    sizes = [n]*world if pattern=='uniform' else [0,1,n,n//2,0,n*2,n*3//4,n//4]
    if pattern=='single':sizes=[n,0,0,0,0,0,0,0]
    local_n=sizes[rank]
    rows=torch.arange(local_n,device='cuda')
    logical=(rows[:,None]*13+rank*3+torch.arange(8,device='cuda')[None,:]*7)%(world*32)
    if pattern=='single':logical=logical%32
    logical=logical.contiguous();weights=torch.ones((local_n,8),device='cuda',dtype=torch.float32)
    if not local_n:logical=logical.new_empty(logical.shape);weights=weights.new_empty(weights.shape)
    dummy=torch.zeros((local_n,128),device='cuda',dtype=torch.bfloat16)
    dc=deep_ep.Buffer.get_dispatch_config(world);cc=deep_ep.Buffer.get_combine_config(world)
    def native():
        per_rank,per_rdma,per_expert,mask,_=buffer.get_dispatch_layout(logical,world*32)
        return buffer.dispatch(dummy,topk_idx=logical,topk_weights=weights,num_tokens_per_rank=per_rank,
            num_tokens_per_rdma_rank=per_rdma,num_tokens_per_expert=per_expert,is_token_in_rank=mask,
            expert_alignment=128,config=dc)[4]
    def reconstructed(known=False):
        _,_,_,mask,_=buffer.get_dispatch_layout(logical,world*32)
        return construct_handle(mask,channels,sizes if known else None)
    expected=native();actual=reconstructed();known=reconstructed(True)
    exact=[torch.equal(a,b) for a,b in zip(expected,actual)]
    known_exact=[torch.equal(a,b) for a,b in zip(expected,known)]
    failure=torch.tensor([int(not all(exact+known_exact))],device='cuda');dist.all_reduce(failure)
    result=dict(rank=rank,pattern=pattern,nominal_rows=n,source_rows=local_n,actual_receive_rows=expected[3].numel(),
        actual_exact_native_fields=exact,actual_known_count_exact_fields=known_exact,
        actual_native_shapes=[list(t.shape) for t in expected],combined_mismatches=None,measurements=[])
    if diagnostic_only:
        per_rank,_,_,mask,_=buffer.get_dispatch_layout(logical,world*32)
        result.update(native_rank_prefix=expected[0].cpu().tolist(),constructed_rank_prefix=actual[0].cpu().tolist(),
                      known_rank_prefix=known[0].cpu().tolist(),actual_local_layout_counts=per_rank.cpu().tolist(),
                      actual_local_mask_counts=mask.sum(dim=0).cpu().tolist())
        return result
    if int(failure):return result
    # Only launch native combine after every actual handle field matches on all ranks.
    partial=torch.sin(torch.arange(expected[3].numel()*7168,device='cuda',dtype=torch.float32).reshape(-1,7168)/31+rank).to(torch.bfloat16)
    reference=buffer.combine(partial,expected,config=cc)[0].clone()
    probe=buffer.combine(partial,actual,config=cc)[0]
    probe_known=buffer.combine(partial,known,config=cc)[0]
    result['combined_mismatches']=int((reference!=probe).sum())+int((reference!=probe_known).sum())
    failure=torch.tensor([result['combined_mismatches']],device='cuda');dist.all_reduce(failure)
    if int(failure):return result
    modes={'native':native,'constructed':reconstructed,'constructed_known':lambda:reconstructed(True)}
    for _ in range(2):
        for action in modes.values():action()
    for iteration in range(5):
        order=list(modes) if iteration%2==0 else list(reversed(modes))
        for name in order:
            dist.barrier();torch.cuda.synchronize()
            start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
            host=time.perf_counter();start.record();value=modes[name]();stop.record();torch.cuda.synchronize()
            result['measurements'].append(dict(mode=name,iteration=iteration,gpu_ms=start.elapsed_time(stop),host_ms=1000*(time.perf_counter()-host)))
            if not all(torch.equal(a,b) for a,b in zip(native(),value)):
                result['timed_handle_mismatch']=True
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--diagnostic-only',action='store_true');args=parser.parse_args()
    rank,world,device=(int(os.environ[k]) for k in ('RANK','WORLD_SIZE','LOCAL_RANK'))
    if world!=8:raise ValueError('Expected eight ranks')
    torch.cuda.set_device(device);dist.init_process_group('nccl',device_id=torch.device('cuda',device))
    channels=deep_ep.Buffer.num_sms//2
    buffer=deep_ep.Buffer(dist.group.WORLD,512*1024**2,0,explicitly_destroy=True)
    try:
        cases=(('uniform',128),) if args.diagnostic_only else (('uniform',128),('uneven',128),('single',1),('single',1024),('uneven',2048),('uniform',4096))
        for pattern,n in cases:
            local=case(buffer,rank,world,pattern,n,channels,args.diagnostic_only);reports=[None]*world;dist.all_gather_object(reports,local)
            passed=all(all(r['actual_exact_native_fields']+r['actual_known_count_exact_fields']) and r['combined_mismatches']==0 and not r.get('timed_handle_mismatch') for r in reports)
            if rank==0:
                args.out.mkdir(parents=True,exist_ok=True);(args.out/f'{pattern}-{n}.json').write_text(json.dumps(reports,indent=2)+'\n')
                print(pattern,n,'all six metadata fields and native combine exact',passed,flush=True)
            if not passed and not args.diagnostic_only:raise ValueError('Actual handle or combine mismatch: no serving integration')
            dist.barrier()
    except BaseException:
        traceback.print_exc();raise
    else:
        buffer.destroy();dist.destroy_process_group()


if __name__=='__main__':main()
