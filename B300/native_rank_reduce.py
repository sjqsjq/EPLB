"""Reconstruct original ownership groups using the native gather and DeepEP combine."""
import torch
import torch.distributed as dist


def logical_ids(physical_ids, mapping):
    valid=physical_ids>=0
    if physical_ids.numel():
        torch._assert_async(torch.all(~valid | (physical_ids<mapping.numel())), 'Route outside live map')
    ids=mapping[torch.where(valid,physical_ids.long(),0)]
    return torch.where(valid,ids,-1).long().contiguous()


def wait(event,async_finish):
    if async_finish:event.current_stream_wait()


def bare_combine(buffer,handle,payload,config,async_finish):
    previous=buffer.capture() if async_finish else None
    out,_,event=buffer.combine(payload,handle,async_finish=async_finish,previous_event=previous,
                              allocate_on_comm_stream=previous is not None,config=config)
    wait(event,async_finish)
    return out,event


def native_partial(experts,ids,weights,index):
    """Use the exact runtime gather kernel, including its FP32 FMA and BF16 cast."""
    from sglang.srt.layers.moe.ep_moe.kernels import ep_gather
    out=experts.new_empty((ids.shape[0],experts.shape[1]),dtype=torch.bfloat16)
    if ids.shape[0]:ep_gather(experts,ids.contiguous(),weights.contiguous(),index.contiguous(),out)
    return out


def combine_native_rank(buffer,physical_handle,contributions,weights,logical,group_rank,world,slots,
                        dispatch_config,combine_config,alignment,async_finish,group,verify_native=False):
    if weights.shape!=logical.shape or contributions.experts.dtype!=torch.bfloat16:
        raise ValueError('Original rank reconstruction requires matching BF16 contributions and source routes')
    if not weights.shape[0]:
        # Empty slices can retain non-null backing storage while a newly
        # allocated empty tensor has a null pointer. DeepEP requires these
        # two optional top-k pointers to be null or non-null together.
        weights=weights.new_empty(weights.shape)
        logical=logical.new_empty(logical.shape)
    else:
        weights=weights.contiguous()
        logical=logical.contiguous()
    reference=None
    if verify_native:
        if contributions.local_weights is None:raise ValueError('Missing native local route weights')
        previous=native_partial(contributions.experts,contributions.local_ids,contributions.local_weights,contributions.output_index)
        reference,_=bare_combine(buffer,physical_handle,previous,combine_config,async_finish)
        reference=reference.clone()
    # Return the real unweighted expert slots to their source, as in the
    # independently verified virtual-rank diagnostic.
    experts=[]
    for slot in range(weights.shape[1]):
        result,_=bare_combine(buffer,physical_handle,contributions.payload(slot),combine_config,async_finish)
        experts.append(result)
    n,k=weights.shape;hidden=contributions.experts.shape[1]
    flat=torch.stack(experts,dim=1).reshape(n*k,hidden).contiguous()
    index=torch.arange(n*k,device=weights.device,dtype=torch.int32).reshape(n,k)
    groups=torch.where(logical>=0,logical//slots,-1)
    # Rebuild the actual native communication handle in the original logical
    # ownership. The cached dispatch preserves the matching destination row
    # order. Each receiving rank retains only its own BF16 partial.
    previous=buffer.capture() if async_finish else None
    per_rank,per_rdma,per_expert,in_rank,event=buffer.get_dispatch_layout(logical,world*slots,
        previous_event=previous,async_finish=async_finish,allocate_on_comm_stream=previous is not None)
    wait(event,async_finish)
    original_handle=None;local_partial=None
    for rank in range(world):
        ids=torch.where(groups==rank,0,-1).to(torch.int64)
        partial=native_partial(flat,ids,weights,index)
        previous=buffer.capture() if async_finish else None
        if rank==0:
            recv,_,_,_,original_handle,event=buffer.dispatch(partial,topk_idx=logical,topk_weights=weights,
                num_tokens_per_rank=per_rank,num_tokens_per_rdma_rank=per_rdma,num_tokens_per_expert=per_expert,
                is_token_in_rank=in_rank,expert_alignment=alignment,config=dispatch_config,previous_event=previous,
                async_finish=async_finish,allocate_on_comm_stream=previous is not None)
        else:
            recv,_,_,_,_,event=buffer.dispatch(partial,handle=original_handle,expert_alignment=alignment,config=dispatch_config,
                previous_event=previous,async_finish=async_finish,allocate_on_comm_stream=previous is not None)
        wait(event,async_finish)
        if rank==group_rank:local_partial=recv
    if original_handle is None or local_partial is None:raise ValueError('Missing original logical rank partial')
    result,event=bare_combine(buffer,original_handle,local_partial,combine_config,async_finish)
    if reference is not None:
        local=torch.tensor([int((result!=reference).sum()),result.numel()],device=result.device,dtype=torch.int64)
        dist.all_reduce(local,group=group)
        differing,elements=local.tolist()
        if differing:
            raise ValueError(f'Native-rank combine differs from same-input native gather/combine: {differing}/{elements} elements')
    return result,event
