"""Experimental normal-DeepEP diagnostic with source-ordered top-k reduction."""
from typing import NamedTuple

import torch


class SlotContributions(NamedTuple):
    experts: torch.Tensor
    local_ids: torch.Tensor
    output_index: torch.Tensor

    def payload(self, slot):
        # A normal DeepEP destination may receive zero routed rows even when
        # another rank owns all source tokens. No gather or reduction kernel
        # is needed for its empty payload, but the collective still runs.
        if self.local_ids.shape[0] == 0:
            if self.output_index.shape != self.local_ids.shape:
                raise ValueError('Empty destination index shape mismatch')
            return self.experts.new_zeros((0,self.experts.shape[1]))
        valid=self.local_ids[:,slot]>=0
        index=self.output_index[:,slot].long()
        torch._assert_async(torch.all(~valid|((index>=0)&(index<self.experts.shape[0]))),
                            'Invalid local MoE expert contribution index')
        if self.experts.shape[0]==0:
            return self.experts.new_zeros((len(valid),self.experts.shape[1]))
        selected=self.experts.index_select(0,torch.where(valid,index,0))
        return torch.where(valid[:,None],selected,0).contiguous()


def add_slot(accumulator, combined, weights, slot):
    if combined.shape[0]!=weights.shape[0] or weights.ndim!=2:
        raise ValueError('Source weighting shape differs from dispatched tokens')
    contribution=combined.float()*weights[:,slot,None].float()
    return contribution if accumulator is None else accumulator.add_(contribution)


def combine_slots(buffer,handle,contributions,weights,config,async_finish):
    """Each collective transports a single unweighted BF16 top-k slot.

    Exactly one destination rank owns each original slot; all other rank
    payloads for that slot are zero. The source applies its original weights
    and accumulates in slot order, without BF16 rank-partial rounding.
    """
    if (contributions.experts.dtype!=torch.bfloat16 or
            contributions.local_ids.shape!=contributions.output_index.shape or
            weights.shape[1]!=contributions.local_ids.shape[1]):
        raise ValueError('Unsupported canonical combine tensor layout')
    accumulator=None
    event=None
    for slot in range(weights.shape[1]):
        payload=contributions.payload(slot)
        previous_event=buffer.capture() if async_finish else None
        combined,_,event=buffer.combine(payload,handle,async_finish=async_finish,
            previous_event=previous_event,allocate_on_comm_stream=previous_event is not None,config=config)
        if async_finish:
            event.current_stream_wait()
        accumulator=add_slot(accumulator,combined,weights,slot)
    if accumulator is None:
        raise ValueError('Missing top-k contributions')
    return accumulator.to(torch.bfloat16),event
