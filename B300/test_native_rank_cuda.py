"""Real eight-rank native gather/combine equivalence under permuted ownership."""
import os
import torch
import torch.distributed as dist
import deep_ep

def case(buffer,rank,world,permutation,serial,sparse,verify,direct=False):
    from sglang.srt.layers.moe.canonical_moe_reduce import SlotContributions
    from sglang.srt.layers.moe.native_rank_reduce import combine_native_rank
    n,hidden,topk=(16 if not serial or rank==0 else 0),128,4
    total=world*2
    base=torch.arange(n*hidden,device='cuda',dtype=torch.float32).reshape(n,hidden)
    x=(torch.sin(base/31)+rank/13).to(torch.bfloat16)
    logical=(torch.arange(n,device='cuda')[:,None]+torch.arange(topk,device='cuda')*3+rank)%total
    if sparse:logical=torch.arange(topk,device='cuda')[None,:].expand(n,topk)
    weights=torch.softmax(torch.cos(torch.arange(n*topk,device='cuda',dtype=torch.float32).reshape(n,topk)/7),dim=1)
    if not n:
        logical=logical.new_empty((0,topk))
        weights=weights.new_empty((0,topk))
    physical=permutation[logical]
    dc=deep_ep.Buffer.get_dispatch_config(world);cc=deep_ep.Buffer.get_combine_config(world)
    per_rank,per_rdma,per_expert,in_rank,event=buffer.get_dispatch_layout(physical,total)
    received,ids,local_weights,_,handle,event=buffer.dispatch(x,topk_idx=physical,topk_weights=weights,
        num_tokens_per_rank=per_rank,num_tokens_per_rdma_rank=per_rdma,num_tokens_per_expert=per_expert,
        is_token_in_rank=in_rank,config=dc)
    torch.cuda.synchronize(x.device)
    print(f"Initial dispatch rank={rank} completed: rows={n}, serial={serial}, sparse={sparse}, verify={verify}",flush=True)
    selected=permutation.argsort()[(ids.clamp_min(0)+2*rank).long()]
    expert_out=(received[:,None,:].float()+selected[:,:,None]/32).to(torch.bfloat16).reshape(-1,hidden).contiguous()
    index=torch.arange(ids.numel(),device='cuda',dtype=torch.int32).reshape(ids.shape)
    contribution=SlotContributions(expert_out,ids,index,local_weights)
    result,_=combine_native_rank(buffer,handle,contribution,weights,logical.contiguous(),rank,world,2,
                                cc,True,dist.group.WORLD,verify,debug=True,direct=direct)
    return result


if __name__=='__main__':
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);device=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device);dist.init_process_group('nccl',device_id=torch.device('cuda',device))
    if world!=8:raise ValueError('Expected eight ranks')
    buffer=deep_ep.Buffer(dist.group.WORLD,512*1024**2,0,explicitly_destroy=True)
    try:
        for serial,sparse in ((False,False),(True,False),(False,True),(True,True)):
            if rank==0:print(f"Native reconstruction test serial={serial}, sparse={sparse}",flush=True)
            first=case(buffer,rank,world,torch.arange(2*world,device='cuda'),serial,sparse,True)
            second=case(buffer,rank,world,torch.arange(2*world-1,-1,-1,device='cuda'),serial,sparse,False)
            direct=case(buffer,rank,world,torch.arange(2*world,device='cuda'),serial,sparse,False,direct=True)
            torch.testing.assert_close(first,second,rtol=0,atol=0)
            torch.testing.assert_close(first,direct,rtol=0,atol=0)
        print(f'Native gather and original DeepEP combine exact on rank {rank}',flush=True)
        dist.barrier()
    finally:
        buffer.destroy();dist.destroy_process_group()
