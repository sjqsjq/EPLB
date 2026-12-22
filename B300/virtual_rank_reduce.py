"""Optional original logical-rank rounding for a source-ordered DeepEP diagnostic."""
import torch


def original_rank_sum(experts, weights, groups, world):
    """Each original ownership group receives its native BF16 partial rounding."""
    if weights.shape != groups.shape or weights.shape[1] != len(experts):
        raise ValueError('Virtual reduction slots or source groups disagree')
    result = torch.zeros_like(experts[0], dtype=torch.float32)
    for rank in range(world):
        partial = torch.zeros_like(result)
        for slot, expert in enumerate(experts):
            gate = torch.where(groups[:, slot] == rank, weights[:, slot], 0).float()
            partial = torch.addcmul(partial, expert.float(), gate[:, None])
        result += partial.to(torch.bfloat16).float()
    return result.to(torch.bfloat16)


def virtual_groups(physical_ids, physical_to_logical, slots_per_rank):
    """Recover original trivial placement ownership from the active live mapping."""
    valid = physical_ids >= 0
    torch._assert_async(torch.all(~valid | (physical_ids < physical_to_logical.numel())),
                        'Physical expert id is outside the live mapping')
    logical = physical_to_logical[torch.where(valid,physical_ids.long(),0)]
    return torch.where(valid, logical // slots_per_rank, -1)


def combine_virtual_slots(buffer,handle,contributions,weights,groups,config,async_finish,world):
    """Transport the actual unweighted BF16 slots, then apply virtual ownership rounding."""
    if contributions.experts.dtype != torch.bfloat16 or weights.shape != groups.shape:
        raise ValueError('Unsupported virtual combine layout')
    experts=[];event=None
    for slot in range(weights.shape[1]):
        payload=contributions.payload(slot)
        previous_event=buffer.capture() if async_finish else None
        combined,_,event=buffer.combine(payload,handle,async_finish=async_finish,
            previous_event=previous_event,allocate_on_comm_stream=previous_event is not None,config=config)
        if async_finish:
            event.current_stream_wait()
        experts.append(combined)
    return original_rank_sum(experts,weights,groups,world),event
