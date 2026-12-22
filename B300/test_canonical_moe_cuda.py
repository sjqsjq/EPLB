"""Eight-rank DeepEP normal diagnostic: source-ordered sum through real dispatch/combine."""
import os
import torch
import torch.distributed as dist
import deep_ep

if __package__:
    from .canonical_moe_reduce import SlotContributions,add_slot,combine_slots
    from .virtual_rank_reduce import virtual_groups,original_rank_sum,combine_virtual_slots
else:
    from canonical_moe_reduce import SlotContributions,add_slot,combine_slots
    from virtual_rank_reduce import virtual_groups,original_rank_sum,combine_virtual_slots


def case(buffer,rank,world,permutation,*,virtual=False,serial=False,sparse=False):
    n,hidden,topk=16 if not serial or rank==0 else 0,128,4; experts=2*world
    base=torch.arange(n*hidden,device='cuda',dtype=torch.float32).reshape(n,hidden)%23/32
    x=(base+rank/16).to(torch.bfloat16)
    logical=(torch.arange(n,device='cuda')[:,None]+torch.arange(topk,device='cuda')*3+rank)%experts
    if sparse:
        logical=torch.arange(topk,device='cuda')[None,:].expand(n,topk)
    weights=torch.softmax(torch.arange(n*topk,device='cuda',dtype=torch.float32).reshape(n,topk)%5,dim=1)
    physical=permutation[logical]
    layout=buffer.get_dispatch_layout(physical,experts)
    per_rank,per_rdma,per_expert,in_rank,event=layout
    received,local_ids,recv_weights,counts,handle,event=buffer.dispatch(x,topk_idx=physical,topk_weights=weights,
        num_tokens_per_rank=per_rank,num_tokens_per_rdma_rank=per_rdma,num_tokens_per_expert=per_expert,
        is_token_in_rank=in_rank,config=deep_ep.Buffer.get_dispatch_config(world))
    inverse=permutation.argsort();global_slot=(local_ids.clamp_min(0)+2*rank).long()
    selected=inverse[global_slot].to(torch.float32)
    expert_out=(received[:,None,:].float()+selected[:,:,None]/32).to(torch.bfloat16).reshape(-1,hidden).contiguous()
    indices=torch.arange(local_ids.numel(),device='cuda',dtype=torch.long).reshape(local_ids.shape)
    contributions=SlotContributions(expert_out,local_ids,indices)
    config=deep_ep.Buffer.get_combine_config(world)
    if virtual:
        groups=virtual_groups(physical,permutation.argsort(),2)
        combined,event=combine_virtual_slots(buffer,handle,contributions,weights,groups,config,True,world)
        source=[(x.float()+logical[:,slot,None].float()/32).to(torch.bfloat16).cpu() for slot in range(topk)]
        expected=original_rank_sum(source,weights.cpu(),(logical//2).cpu(),world).cuda()
        torch.testing.assert_close(combined,expected,rtol=0,atol=0)
        return combined
    combined,event=combine_slots(buffer,handle,contributions,weights,config,True)
    expected=None
    for slot in range(topk):
        expert=(x.float()+logical[:,slot,None].float()/32).to(torch.bfloat16)
        expected=add_slot(expected,expert,weights,slot)
    torch.testing.assert_close(combined,expected.to(torch.bfloat16),rtol=0,atol=0)
    return combined


if __name__=='__main__':
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);device=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=torch.device('cuda',device))
    if world!=8:raise ValueError('Run on eight ranks')
    buffer=deep_ep.Buffer(dist.group.WORLD,512*1024**2,0,explicitly_destroy=True)
    try:
        virtual=os.environ.get('AERO_VIRTUAL_RANK_SUM')=='1'
        for serial,sparse in ((False,False),(True,False),(False,True),(True,True)):
            first=case(buffer,rank,world,torch.arange(2*world,device='cuda'),virtual=virtual,serial=serial,sparse=sparse)
            second=case(buffer,rank,world,torch.arange(2*world-1,-1,-1,device='cuda'),virtual=virtual,serial=serial,sparse=sparse)
            torch.testing.assert_close(first,second,rtol=0,atol=0)
        print(f'canonical normal DeepEP layout invariant rank {rank}',flush=True)
        dist.barrier()
    finally:
        buffer.destroy();dist.destroy_process_group()
