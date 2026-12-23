"""Lossless variable-size sparse slot exchange across the eight expert ranks."""
import math

import torch
import torch.distributed as dist


def exchange(destination, tensors, world, fused=False, count_optimized=False):
    """Exchange variable numbers of records, preserving alignment across tensors."""
    order = torch.argsort(destination, stable=True)
    if count_optimized:
        send = destination.new_zeros((world,),dtype=torch.int64)
        send.scatter_add_(0,destination,torch.ones_like(destination,dtype=torch.int64))
    else:
        send = torch.bincount(destination, minlength=world).to(torch.int64)
        total = send.sum()
        dist.all_reduce(total)
        if int(total)==0:
            return [tensor.new_empty((0, *tensor.shape[1:])) for tensor in tensors]
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    if count_optimized:
        send_counts,recv_counts=torch.stack((send,recv)).tolist()
    else:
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
