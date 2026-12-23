"""Reconstruct DeepEP 1.2.1 intranode combine metadata from exact logical rank masks.

The algorithm follows the locally installed intranode notify/dispatch channel
geometry. Serving use requires an exact original-handle comparison on the
installed backend and full native-output gates.
"""
import torch
import torch.distributed as dist


def construct_handle(mask, channels, rows_per_rank=None):
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 8 or mask.ndim != 2 or mask.shape[1] != world or mask.dtype != torch.bool or channels <= 0:
        raise ValueError('Expected one-node eight-rank normal DeepEP boolean rank mask')
    n = mask.shape[0]
    if rows_per_rank is None:
        local_size = torch.tensor([n], device=mask.device, dtype=torch.int32)
        sizes = torch.empty(world, device=mask.device, dtype=torch.int32)
        dist.all_gather_into_tensor(sizes, local_size)
        rows_per_rank = sizes.tolist()
    else:
        if len(rows_per_rank) != world or rows_per_rank[rank] != n:
            raise ValueError('Actual local source count differs from supplied global geometry')
        sizes = torch.tensor(rows_per_rank, device=mask.device, dtype=torch.int32)
    max_n = max(rows_per_rank)
    if max_n <= 0:
        raise ValueError('No globally dispatched source rows')
    # Only the exact token-to-rank membership is transmitted; no hidden
    # states, top-k weights or expert tensors are sent in this collective.
    payload = torch.zeros((max_n, world), device=mask.device, dtype=torch.uint8)
    payload[:n] = mask
    gathered = torch.empty((world*max_n, world), device=mask.device, dtype=torch.uint8)
    dist.all_gather_into_tensor(gathered, payload)
    gathered = gathered.reshape(world, max_n, world)
    prefix = torch.cat((torch.zeros((world, 1, world), device=mask.device, dtype=torch.int32),
                        gathered.cumsum(dim=1, dtype=torch.int32)), dim=1)
    # DeepEP partitions each source into ceil(n / channels) consecutive rows.
    channel_width = (sizes + channels - 1) // channels
    boundaries = torch.minimum(channel_width[:,None] * torch.arange(channels+1, device=mask.device), sizes[:,None])
    offsets = prefix.gather(1, boundaries[:,:,None].expand(-1,-1,world))
    # The installed backend returns only this destination column in the
    # rank-prefix tensor; the other columns are zero in its actual handle.
    rank_prefix = torch.zeros((world,world),device=mask.device,dtype=torch.int32)
    rank_prefix[:,rank] = offsets[:,-1,rank].cumsum(dim=0,dtype=torch.int32)
    send_channel_prefix = offsets[rank,1:,:].transpose(0,1).contiguous()
    recv_channel_prefix = offsets[:,:-1,rank].contiguous()
    # DeepEP receives each source in rank-major, channel-major, token order.
    source_indices = torch.where(gathered[:,:,rank].bool())[1].to(torch.int32).contiguous()
    if n:
        local_channel = torch.arange(n,device=mask.device) // ((n+channels-1)//channels)
        head = prefix[rank,1:n+1] - offsets[rank,local_channel] - 1
        send_head = torch.where(mask,head,-1).to(torch.int32).contiguous()
    else:
        send_head = torch.empty((0,world),device=mask.device,dtype=torch.int32)
    return (rank_prefix, send_channel_prefix, recv_channel_prefix, source_indices, mask.contiguous(), send_head)
