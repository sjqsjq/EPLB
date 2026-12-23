"""Test a sparse moved-slot exchange followed by original-rank native reduction.

This is a separate eight-rank synthetic prototype. It has no serving integration.
"""
import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path

import deep_ep
import torch
import torch.distributed as dist
from sglang.srt.layers.moe.canonical_moe_reduce import SlotContributions
from sglang.srt.layers.moe.native_rank_reduce import combine_native_rank, native_partial


def exchange(destination, tensors, world, fused=False):
    """Exchange variable numbers of records, preserving alignment across tensors."""
    order = torch.argsort(destination, stable=True)
    send = torch.bincount(destination, minlength=world).to(torch.int64)
    total = send.sum()
    dist.all_reduce(total)
    if int(total)==0:
        return [tensor.new_empty((0, *tensor.shape[1:])) for tensor in tensors]
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    send_counts, recv_counts = send.tolist(), recv.tolist()
    if fused:
        # Send values, integer keys, and FP32 weights without numerical casts
        # in one byte-wise collective. Row counts remain the same.
        widths=[math.prod(tensor.shape[1:])*tensor.element_size() for tensor in tensors]
        packed=torch.cat([tensor[order].contiguous().view(torch.uint8).reshape(len(order),width)
                          for tensor,width in zip(tensors,widths)],dim=1).contiguous()
        output=packed.new_empty((sum(recv_counts),sum(widths)))
        dist.all_to_all_single(output,packed,recv_counts,send_counts)
        result=[];offset=0
        for tensor,width in zip(tensors,widths):
            # A singleton slice can keep the packed row stride even after
            # contiguous(), which is invalid for a dtype reinterpretation.
            part = output.new_empty((sum(recv_counts), width))
            part.copy_(output[:, offset:offset+width])
            part = part.view(tensor.dtype)
            result.append(part.reshape(sum(recv_counts),*tensor.shape[1:]))
            offset+=width
        return result
    result = []
    for tensor in tensors:
        output = tensor.new_empty((sum(recv_counts), *tensor.shape[1:]))
        dist.all_to_all_single(output, tensor[order].contiguous(), recv_counts, send_counts)
        result.append(output)
    return result


def restore_original_slots(handle, contributions, mapping, rank, world, slots,
                           verify_sources=None, validate=True, fused=False):
    prefix, _, _, source_indices, _, _ = handle
    received_rows = contributions.local_ids.shape[0]
    boundaries = prefix[:, rank].contiguous()
    if validate and int(boundaries[-1]) != received_rows:
        raise ValueError('Unexpected DeepEP rank-prefix layout')
    source_ranks = torch.bucketize(torch.arange(received_rows, device='cuda', dtype=boundaries.dtype),
                                   boundaries, right=True).long()
    source_indices = source_indices.long()
    if verify_sources is not None:
        # The synthetic input explicitly embeds these indices so the metadata
        # interpretation is independently checked before trusting the exchange.
        torch.testing.assert_close(source_ranks, verify_sources[:, 0].long(), rtol=0, atol=0)
        torch.testing.assert_close(source_indices, verify_sources[:, 1].long()+128*verify_sources[:, 2].long(), rtol=0, atol=0)
    local_ids = contributions.local_ids
    row, slot = torch.where(local_ids >= 0)
    physical = local_ids[row, slot].long() + rank * slots
    original = mapping[physical] // slots
    keys = torch.stack((source_ranks[row], source_indices[row], slot), dim=1)
    values = contributions.experts[contributions.output_index[row, slot].long()]
    weights = contributions.local_weights[row, slot]
    moved = original != rank
    incoming_keys, incoming_values, incoming_weights = exchange(
        original[moved], (keys[moved], values[moved], weights[moved]), world,fused)
    all_keys = torch.cat((keys[~moved], incoming_keys))
    all_values = torch.cat((values[~moved], incoming_values))
    all_weights = torch.cat((weights[~moved], incoming_weights))

    return all_keys, all_values, all_weights, int(moved.sum()) if validate else None, len(keys)


def sparse_reduce(handle, contributions, mapping, rank, world, slots, source_rows, topk,
                  verify_sources=None, validate=True, fused=False):
    all_keys, all_values, all_weights, moved, routed = restore_original_slots(
        handle, contributions, mapping, rank, world, slots, verify_sources, validate, fused)
    # Form exactly the original destination's slot-ordered FP32 FMA/BF16
    # partial. Moving just the weighted sums would change rounding.
    if fused:
        # Local source indices are nonnegative int32 values from the actual
        # DeepEP handle. One scalar key gives the same original group identity.
        encoded=(all_keys[:,0]<<32)|all_keys[:,1]
        unique,inverse=torch.unique(encoded,sorted=True,return_inverse=True)
        groups=torch.stack((unique>>32,unique&0xffffffff),dim=1)
    else:
        groups, inverse = torch.unique(all_keys[:, :2], dim=0, sorted=True, return_inverse=True)
    ids = torch.full((len(groups), topk), -1, dtype=torch.int64, device='cuda')
    index = torch.zeros((len(groups), topk), dtype=torch.int32, device='cuda')
    group_weights = torch.zeros((len(groups), topk), dtype=all_weights.dtype, device='cuda')
    key_slots = all_keys[:, 2]
    ids[inverse, key_slots] = 0
    index[inverse, key_slots] = torch.arange(len(all_keys), device='cuda', dtype=torch.int32)
    group_weights[inverse, key_slots] = all_weights
    if validate and int((ids>=0).sum()) != len(all_keys):
        raise ValueError('Duplicate original group/source slot')
    partial = native_partial(all_values.contiguous(), ids, group_weights, index)

    # The second exchange returns only one BF16 partial per original group;
    # the source adds those partials in the original DeepEP rank order.
    original_rank = torch.full_like(groups[:, 1], rank)
    final_keys, final_partials = exchange(groups[:, 0], (torch.stack((groups[:, 1], original_rank), dim=1), partial), world,fused)
    result = torch.zeros((source_rows, contributions.experts.shape[1]), device='cuda', dtype=torch.float32)
    if fused:
        # Scatter each original group's unique partial once and retain the
        # native increasing-rank FP32 addition order explicitly.
        offsets=final_keys[:,1]*source_rows+final_keys[:,0]
        if validate and offsets.unique().numel()!=offsets.numel():
            raise ValueError('Duplicate original-rank partial for one source row')
        dense=final_partials.new_zeros((world*source_rows,final_partials.shape[1]))
        dense[offsets]=final_partials
        for rank_partial in dense.reshape(world,source_rows,-1):
            result.add_(rank_partial.float())
    else:
        for original_rank in range(world):
            selected = final_keys[:, 1] == original_rank
            indices = final_keys[selected, 0]
            if validate and indices.unique().numel() != indices.numel():
                raise ValueError('Duplicate original-rank partial for one source row')
            result.index_add_(0, indices, final_partials[selected].float())
    return result.to(torch.bfloat16), moved, routed, len(groups)


def case(buffer, rank, world, n, hidden, permutation, scenario, timed=False, fused=False):
    slots, topk = 32, 8
    rows = torch.arange(n, device='cuda')
    columns = torch.arange(hidden, device='cuda')
    x = torch.sin((rows[:, None] * hidden + columns) / 31 + rank / 13).to(torch.bfloat16)
    x[:, 0] = rank
    x[:, 1] = rows % 128
    x[:, 2] = rows // 128
    logical = (rows[:, None] * 13 + rank * 3 + torch.arange(topk, device='cuda')[None, :] * 7) % (world * slots)
    # Include multiple selected experts in an original rank and tokens with no
    # physical destination on certain ranks, unlike a uniform all-rank route.
    weights = torch.softmax(torch.cos(torch.arange(n * topk, device='cuda', dtype=torch.float32).reshape(n, topk) / 7), dim=1)
    dc, cc = deep_ep.Buffer.get_dispatch_config(world), deep_ep.Buffer.get_combine_config(world)

    def dispatch(mapping):
        physical = mapping[logical]
        per_rank, per_rdma, per_expert, in_rank, _ = buffer.get_dispatch_layout(physical, world * slots)
        received, ids, local_weights, _, handle, _ = buffer.dispatch(x,topk_idx=physical, topk_weights=weights,
            num_tokens_per_rank=per_rank,num_tokens_per_rdma_rank=per_rdma,num_tokens_per_expert=per_expert,
            is_token_in_rank=in_rank,config=dc)
        torch.cuda.synchronize()
        selected = mapping.argsort()[(ids.clamp_min(0)+rank*slots).long()]
        expert = (received[:, None, :].float() + selected[:, :, None] / 32).to(torch.bfloat16).reshape(-1, hidden).contiguous()
        index = torch.arange(ids.numel(),device='cuda',dtype=torch.int32).reshape(ids.shape)
        return handle, SlotContributions(expert,ids,index,local_weights),received

    identity = torch.arange(world*slots,device='cuda')
    original_handle, original_experts, _ = dispatch(identity)
    native, _ = combine_native_rank(buffer,original_handle,original_experts,weights,logical.contiguous(),rank,world,slots,cc,True,dist.group.WORLD,False,direct=True)
    native = native.clone()
    handle, experts, received = dispatch(permutation)
    full, _ = combine_native_rank(buffer,handle,experts,weights,logical.contiguous(),rank,world,slots,cc,True,dist.group.WORLD,False,direct=False)
    full = full.clone()
    dist.barrier()
    sparse, moved, routed, groups = sparse_reduce(handle,experts,permutation.argsort(),rank,world,slots,n,topk,received,fused=fused)
    torch.cuda.synchronize()
    report=dict(rank=rank,scenario=scenario,rows=n,hidden=hidden,fused_metadata=fused,moved_slots=moved,routed_slots=routed,
                original_groups=groups,output_elements=n*hidden,full_native_mismatches=int((full!=native).sum()),
                sparse_native_mismatches=int((sparse!=native).sum()),sparse_full_mismatches=int((sparse!=full).sum()))
    if timed:
        mismatch=torch.tensor(sum(report[key] for key in ('full_native_mismatches','sparse_native_mismatches','sparse_full_mismatches')),device='cuda')
        dist.all_reduce(mismatch)
        if int(mismatch):return report
        def reduce(mode):
            if mode=='full':
                return combine_native_rank(buffer,handle,experts,weights,logical.contiguous(),rank,world,slots,cc,True,dist.group.WORLD,False,direct=False)[0]
            return sparse_reduce(handle,experts,permutation.argsort(),rank,world,slots,n,topk,validate=False,fused=fused)[0]
        for _ in range(2):
            reduce('full');reduce('sparse')
        report['measurements']=[]
        for iteration in range(5):
            for mode in ('full','sparse') if iteration%2==0 else ('sparse','full'):
                dist.barrier();torch.cuda.synchronize()
                start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
                host=time.perf_counter();start.record()
                result=reduce(mode)
                stop.record();torch.cuda.synchronize()
                report['measurements'].append(dict(mode=mode,iteration=iteration,gpu_ms=start.elapsed_time(stop),host_ms=(time.perf_counter()-host)*1000))
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--timed',action='store_true')
    parser.add_argument('--fused',action='store_true')
    args=parser.parse_args()
    rank,world,device=(int(os.environ[key]) for key in ('RANK','WORLD_SIZE','LOCAL_RANK'))
    if world!=8:raise ValueError('Expected eight ranks')
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=torch.device('cuda',device))
    buffer=deep_ep.Buffer(dist.group.WORLD,512*1024**2,0,explicitly_destroy=True)
    try:
        identity=torch.arange(world*32,device='cuda');sparse=identity.clone()
        sparse[0],sparse[32]=identity[32],identity[0]
        sparse[7],sparse[99]=identity[99],identity[7]
        dense=identity.flip(0)
        tests=(('identity',identity),('sparse',sparse),('dense',dense))
        cases=[(name,mapping,n) for n in (128,512) for name,mapping in tests[1:]] if args.timed else [(name,mapping,64) for name,mapping in tests]
        exact=True
        for name,mapping,n in cases:
            local=case(buffer,rank,world,n,7168,mapping,name,args.timed,args.fused)
            all_ranks=[None]*world
            dist.all_gather_object(all_ranks,local)
            exact=exact and all(not r['full_native_mismatches'] and not r['sparse_native_mismatches'] and not r['sparse_full_mismatches'] for r in all_ranks)
            if rank==0:
                args.out.mkdir(parents=True,exist_ok=True)
                label=f'{name}-{n}' if args.timed else name
                (args.out/f'{label}.json').write_text(json.dumps(all_ranks,indent=2)+'\n')
                print(name, 'moved=',sum(r['moved_slots'] for r in all_ranks),'sparse mismatches=',sum(r['sparse_native_mismatches'] for r in all_ranks),flush=True)
            dist.barrier()
        if not exact:raise ValueError('Sparse or full reconstruction did not exactly match native output')
    except BaseException:
        # Report rank-local errors before any collective cleanup that could
        # block ranks which have already diverged. torchrun stops peers.
        traceback.print_exc()
        raise
    else:
        buffer.destroy();dist.destroy_process_group()


if __name__=='__main__':
    main()
