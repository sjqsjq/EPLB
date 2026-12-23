"""Optional fused accumulation of valid physical router IDs into an int64 histogram."""
import torch
import triton
import triton.language as tl


@triton.jit
def _count_ids(ids, target, count, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    offsets=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    values=tl.load(ids+offsets,offsets<count,other=-1).to(tl.int64)
    valid=(offsets<count)&(values>=0)&(values<EXPERTS)
    index=tl.where(valid,values,0)
    tl.atomic_add(target+index,tl.full((BLOCK,),1,tl.int64),sem='relaxed',mask=valid)


def original_count(ids,target,experts):
    flat=ids.reshape(-1)
    mask=(flat>=0)&(flat<experts)
    target.scatter_add_(0,flat.masked_fill(~mask,0).long(),mask.long())


def fused_count(ids,target,experts):
    """Return whether the contiguous CUDA implementation was selected."""
    if (not ids.is_cuda or not target.is_cuda or ids.device!=target.device
            or ids.dtype not in (torch.int32,torch.int64) or target.dtype!=torch.int64
            or target.ndim!=1 or target.numel()!=experts or not target.is_contiguous()
            or not ids.is_contiguous()):
        original_count(ids,target,experts)
        return False
    count=ids.numel()
    if count:
        _count_ids[(triton.cdiv(count,256),)](ids,target,count,EXPERTS=experts,BLOCK=256,num_warps=4)
    return True
