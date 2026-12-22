"""Reconstruct original ownership groups with native gather and rank-ordered sums."""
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
    try:
        from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather
    except ImportError:
        from sglang.srt.layers.moe.ep_moe.kernels import ep_gather
    out=experts.new_empty((ids.shape[0],experts.shape[1]),dtype=torch.bfloat16)
    if ids.shape[0]:ep_gather(experts,ids.contiguous(),weights.contiguous(),index.contiguous(),out)
    return out


def combine_native_rank(buffer,physical_handle,contributions,weights,logical,group_rank,world,slots,
                        combine_config,async_finish,group,verify_native=False,debug=False,direct=False,observer=None):
    if weights.shape!=logical.shape or contributions.experts.dtype!=torch.bfloat16:
        raise ValueError('Original rank reconstruction requires matching BF16 contributions and source routes')
    if direct and not verify_native and observer is None:
        if contributions.local_weights is None:
            raise ValueError('Native fast path requires actual local route weights')
        partial=native_partial(contributions.experts,contributions.local_ids,contributions.local_weights,contributions.output_index)
        return bare_combine(buffer,physical_handle,partial,combine_config,async_finish)
    if not weights.shape[0]:
        # Empty slices can retain non-null backing storage while a newly
        # allocated empty tensor has a null pointer. DeepEP requires these
        # two optional top-k pointers to be null or non-null together.
        weights=weights.new_empty(weights.shape)
        logical=logical.new_empty(logical.shape)
    else:
        weights=weights.contiguous()
        logical=logical.contiguous()
    def phase(name):
        if debug:
            torch.cuda.synchronize(weights.device)
            print(f"Native reconstruction rank={group_rank} completed {name}, source_rows={weights.shape[0]}, "
                  f"logical_pointer_present={bool(logical.data_ptr())}, weight_pointer_present={bool(weights.data_ptr())}",flush=True)
    phase('route preparation')
    reference=None
    if verify_native or observer is not None:
        if contributions.local_weights is None:raise ValueError('Missing native local route weights')
        previous=native_partial(contributions.experts,contributions.local_ids,contributions.local_weights,contributions.output_index)
        reference,_=bare_combine(buffer,physical_handle,previous,combine_config,async_finish)
        reference=reference.clone()
        if observer is not None:observer('native_current',previous,reference)
        if not verify_native:reference=None
        phase('native reference combine')
    # Return the real unweighted expert slots to their source, as in the
    # independently verified virtual-rank diagnostic.
    experts=[]
    for slot in range(weights.shape[1]):
        result,event=bare_combine(buffer,physical_handle,contributions.payload(slot),combine_config,async_finish)
        experts.append(result)
        phase(f'actual slot {slot} combine')
    n,k=weights.shape;hidden=contributions.experts.shape[1]
    flat=torch.stack(experts,dim=1).reshape(n*k,hidden).contiguous()
    index=torch.arange(n*k,device=weights.device,dtype=torch.int32).reshape(n,k)
    groups=torch.where(logical>=0,logical//slots,-1)
    # The intranode DeepEP combine kernel enumerates source ranks in
    # increasing rank order, accumulates BF16 partials in FP32, then casts
    # once to BF16. Reuse the exact native local gather kernel and that
    # same rank order at the source; no second dispatch is necessary.
    result=torch.zeros((n,hidden),device=weights.device,dtype=torch.float32)
    for rank in range(world):
        ids=torch.where(groups==rank,0,-1).to(torch.int64)
        partial=native_partial(flat,ids,weights,index)
        if observer is not None:observer('original_partial',rank,partial)
        result.add_(partial.float())
        phase(f'native gather of original rank {rank}')
    result=result.to(torch.bfloat16)
    phase('source original-rank sum')
    if observer is not None:observer('reconstructed',result,flat.reshape(n,k,hidden))
    if reference is not None:
        local=torch.tensor([int((result!=reference).sum()),result.numel()],device=result.device,dtype=torch.int64)
        dist.all_reduce(local,group=group)
        differing,elements=local.tolist()
        if differing:
            raise ValueError(f'Native-rank combine differs from same-input native gather/combine: {differing}/{elements} elements')
    return result,event
