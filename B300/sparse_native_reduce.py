"""Reassemble original DeepEP rank partials while moving only changed expert slots."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.layers.moe.native_rank_reduce import bare_combine, native_partial

if __package__:
    from .sparse_exchange import exchange
else:
    from sparse_exchange import exchange


@triton.jit
def _gather_two(
    total_token_num, local_tensor, local_stride0, incoming_tensor, incoming_stride0,
    which, which_stride0, weights, weights_stride0, index, index_stride0,
    output, output_stride0, topk_num: tl.constexpr, BLOCK_D: tl.constexpr,
):
    cur_block = tl.program_id(0).to(tl.int64)
    start_cur_token = tl.program_id(1)
    grid_num = tl.num_programs(1)
    for cur_token_int32 in range(start_cur_token, total_token_num, grid_num):
        cur_token = cur_token_int32.to(tl.int64)
        off_d = tl.arange(0, BLOCK_D)
        accumulator = tl.zeros([BLOCK_D], dtype=tl.float32)
        for topk_index_int32 in range(0, topk_num):
            topk_index = topk_index_int32.to(tl.int64)
            which_tensor = tl.load(which + cur_token * which_stride0 + topk_index)
            if which_tensor >= 0:
                source_index = tl.load(index + cur_token * index_stride0 + topk_index).to(tl.int64)
                acc_weight = tl.load(weights + cur_token * weights_stride0 + topk_index)
                if which_tensor == 0:
                    tmp = tl.load(local_tensor + source_index * local_stride0 + cur_block * BLOCK_D + off_d)
                else:
                    tmp = tl.load(incoming_tensor + source_index * incoming_stride0 + cur_block * BLOCK_D + off_d)
                accumulator += tmp.to(tl.float32) * acc_weight
        tl.store(output + cur_token * output_stride0 + cur_block * BLOCK_D + off_d,
                 accumulator.to(output.dtype.element_ty))


def gather_two(local, incoming, which, weights, index):
    """Preserve the native slot loop and BF16 cast without copying local expert rows."""
    n, hidden = which.shape[0], local.shape[1]
    output = local.new_empty((n, hidden), dtype=torch.bfloat16)
    if not n:
        return output
    # Kernels do not dereference an empty side; use a non-null pointer for it.
    if not local.shape[0]:
        local = incoming
    if not incoming.shape[0]:
        incoming = local
    block = 128 if hidden % 1024 else 1024
    if not hidden or hidden % block:
        raise ValueError('Unsupported native gather hidden alignment')
    grid = (triton.cdiv(hidden, block), min(n, 1024))
    _gather_two[grid](
        n, local, local.stride(0), incoming, incoming.stride(0),
        which, which.stride(0), weights, weights.stride(0), index, index.stride(0),
        output, output.stride(0), topk_num=which.shape[1], num_warps=2, BLOCK_D=block)
    return output


def source_keys(handle, rank, n, validate):
    prefix, _, _, source_indices, _, _ = handle
    boundaries = prefix[:, rank].contiguous()
    if validate and int(boundaries[-1]) != n:
        raise ValueError('Unexpected DeepEP rank prefix')
    source_ranks = torch.bucketize(torch.arange(n, device=boundaries.device, dtype=boundaries.dtype),
                                   boundaries, right=True).long()
    return source_ranks, source_indices.long()


def restore_with_original_handle(buffer, original_handle, physical_handle, contributions,
                                 mapping, rank, world, slots, combine_config, async_finish=True,
                                 validate=False, optimized=True, count_optimized=False):
    """Use source-rank/source-index lookup supporting unequal and empty source ranks."""
    local = contributions.experts
    if local.dtype != torch.bfloat16 or local.stride(1) != 1:
        raise ValueError('Expected native contiguous BF16 expert rows')
    local_ids = contributions.local_ids
    source_rank, source_index = source_keys(physical_handle, rank, local_ids.shape[0], validate)
    row, slot = torch.where(local_ids >= 0)
    physical = local_ids[row, slot].long() + rank * slots
    owner = mapping[physical] // slots
    keys = torch.stack((source_rank[row], source_index[row], slot), dim=1)
    indices = contributions.output_index[row, slot]
    weights = contributions.local_weights[row, slot]
    moved = owner != rank
    incoming_keys, incoming_values, incoming_weights = exchange(
        owner[moved], (keys[moved], local[indices[moved].long()], weights[moved]), world, fused=True,
        count_optimized=count_optimized)
    # Restore the original receive-row ordering from the real logical-layout
    # handle, without assuming equal numbers of source rows on each DP rank.
    n = original_handle[3].numel()
    original_rank, original_index = source_keys(original_handle, rank, n, validate)
    original_codes = (original_rank << 32) | original_index
    ordered, order = original_codes.sort()
    all_keys = torch.cat((keys[~moved], incoming_keys))
    all_codes = (all_keys[:, 0] << 32) | all_keys[:, 1]
    positions = torch.searchsorted(ordered, all_codes)
    if validate and (ordered.unique().numel() != n or (all_codes.numel() and
        (bool((positions >= n).any()) or not torch.equal(ordered[positions], all_codes)))):
        raise ValueError('Restored records differ from original dispatch groups')
    original_rows = order[positions]
    topk = local_ids.shape[1]
    which = torch.full((n, topk), -1, dtype=torch.int64, device=local.device)
    index = torch.zeros((n, topk), dtype=torch.int32, device=local.device)
    group_weights = torch.zeros((n, topk), dtype=weights.dtype, device=local.device)
    num_kept = len(all_keys) - len(incoming_keys)
    group_slots = all_keys[:, 2]
    kept_rows, kept_slots = original_rows[:num_kept], group_slots[:num_kept]
    in_rows, in_slots = original_rows[num_kept:], group_slots[num_kept:]
    which[kept_rows, kept_slots] = 0
    index[kept_rows, kept_slots] = indices[~moved].to(torch.int32)
    group_weights[kept_rows, kept_slots] = weights[~moved]
    which[in_rows, in_slots] = 1
    index[in_rows, in_slots] = torch.arange(len(incoming_keys), dtype=torch.int32, device=local.device)
    group_weights[in_rows, in_slots] = incoming_weights
    if validate and int((which >= 0).sum()) != len(all_keys):
        raise ValueError('Duplicate original expert slot')
    if optimized:
        partial = gather_two(local, incoming_values, which, group_weights, index)
    else:
        values = torch.cat((local[indices[~moved].long()], incoming_values))
        index[kept_rows, kept_slots] = torch.arange(num_kept, dtype=torch.int32, device=local.device)
        index[in_rows, in_slots] += num_kept
        partial = native_partial(values.contiguous(), which, group_weights, index)
    result, event = bare_combine(buffer, original_handle, partial, combine_config, async_finish)
    return result, event, int(moved.sum()) if validate else None, len(keys)


def rebuild_handle(buffer, logical, weights, dummy, world, slots, dispatch_config, expert_alignment=128):
    if not logical.shape[0]:
        logical = logical.new_empty(logical.shape)
        weights = weights.new_empty(weights.shape)
    per_rank, per_rdma, per_expert, in_rank, _ = buffer.get_dispatch_layout(logical, world * slots)
    _, _, _, _, handle, _ = buffer.dispatch(
        dummy, topk_idx=logical, topk_weights=weights,
        num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
        num_tokens_per_expert=per_expert, is_token_in_rank=in_rank, expert_alignment=expert_alignment,
        config=dispatch_config)
    return handle


def combine_sparse_original(buffer, physical_handle, contributions, weights, logical, mapping,
                            rank, world, slots, dispatch_config, combine_config, async_finish=True,
                            validate=False, optimized=True, expert_alignment=128, count_optimized=False):
    """Rebuild original metadata on the real logical topology, then use native combine."""
    if dist.get_world_size() != world or dist.get_rank() != rank:
        raise ValueError('Sparse native reduction currently requires global rank to equal EP rank')
    logical = logical.contiguous()
    weights = weights.contiguous()
    dummy = logical.new_zeros((logical.shape[0], 128), dtype=torch.bfloat16)
    handle = rebuild_handle(buffer, logical, weights, dummy, world, slots, dispatch_config, expert_alignment)
    return restore_with_original_handle(buffer, handle, physical_handle, contributions, mapping,
                                        rank, world, slots, combine_config, async_finish, validate, optimized,
                                        count_optimized)
