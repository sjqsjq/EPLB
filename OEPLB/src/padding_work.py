"""Per-expert work in padded rows for the sampled MoE forwards."""

import math

import numpy as np
import torch
import torch.distributed as dist


class PaddingWorkAccumulator:
    """Accumulate physical-slot costs for a single expert-parallel group.

    Each rank scatters its local top-k IDs into `current`. All ranks call
    `finish_forward` on the same sampling opportunities, including those
    with no local tokens. A slot belongs to exactly one group rank. The
    caller must use the group whose rank order matches physical placement.
    """

    def __init__(self, load_template, tile_size, *, replicated_routes, group=None,
                 chunk_size=16, min_tokens=0, track_metadata=False):
        if tile_size is not None and tile_size < 1:
            raise ValueError("tile_size must be positive or None for observed alignment")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if min_tokens < 0:
            raise ValueError("min_tokens must be nonnegative")
        world = dist.get_world_size(group) if dist.is_initialized() else 1
        rank = dist.get_rank(group) if world > 1 else 0
        layers, experts = load_template.shape
        if experts % world:
            raise ValueError("each rank must own an equal number of physical experts")
        local = experts // world
        self._owned = slice(rank * local, (rank + 1) * local)
        self._group = group
        self._distributed = world > 1
        self._replicated = replicated_routes
        self._tile_size = tile_size
        self._min_tokens = min_tokens
        # With globally summed counts and a fixed tile every rank can compute
        # every slot, so there is no need to reduce the final matrix again.
        self._owner_only = replicated_routes or tile_size is None
        # Last scalar of each message row is its number of eligible input
        # tokens (the gate is per input row, not per top-k assignment).
        self._buffer = load_template.new_zeros((chunk_size, layers * experts + 1))
        self._rows = self._buffer[:, :-1].view(chunk_size, layers, experts)
        self._valid = []
        # Alignment arrives as a Python int from kernel configuration. Upload a
        # single compact table per chunk instead of launching a fill per layer.
        self._blocks = [[0] * layers for _ in range(chunk_size)] if tile_size is None else None
        self._count = 0
        self._has_split_layers = False
        self._split_work = None
        # Last column propagates missing-alignment failures to every rank as
        # part of the window reduction, before any rank uses the padded work.
        self._totals = load_template.new_zeros((2, layers, experts + 1))
        # A migration may drain the counts in the middle of an evaluation
        # window. Keep sample metadata until the scheduler closes the window.
        self._observations = [] if track_metadata else None

    @property
    def current(self):
        return self._rows[self._count]

    def set_block_size(self, layer_id, b):
        """Record the executing kernel's row tile on this physical owner."""
        if self._blocks is not None:
            if b < 1:
                raise ValueError("kernel alignment must be positive")
            self._blocks[self._count][layer_id] = b

    def finish_forward(self, valid_tokens=None):
        """Seal the local input-row count for this globally sampled step."""
        if self._min_tokens and valid_tokens is None:
            raise ValueError("valid_tokens is required when min_tokens is positive")
        if self._replicated:
            # Every rank sees the complete input rows in this routing mode.
            if self._min_tokens and valid_tokens < self._min_tokens:
                self.current.zero_()
                if self._blocks is not None:
                    self._blocks[self._count] = [0] * self._rows.shape[1]
                self._split_work = None
                if self._observations is None:
                    return
                # Retain a zero row to align sampled passes across owners.
            if self._split_work is not None:
                self._totals[1, :, self._owned].add_(self._split_work)
                self._split_work = None
        elif self._min_tokens:
            self._valid.append(valid_tokens)
        self._count += 1
        if self._count == self._rows.shape[0]:
            self._reduce_chunk()

    def add_chunk(self, layer_id, local_topk_ids, block_size):
        """Account one independently aligned call of the chunked Triton kernel."""
        if self._blocks is None or not self._replicated or block_size < 1:
            raise ValueError("chunk counts require replicated routes and an observed tile")
        ids = local_topk_ids.reshape(-1)
        valid = ids >= 0
        # StandardDispatcher has remapped nonlocal experts to -1 and local
        # slots to [0, num_local). Do not synchronize for a variable-size mask.
        if self._split_work is None:
            self._split_work = torch.zeros_like(self._totals[1, :, self._owned])
        totals = self._split_work[layer_id]
        counts = torch.zeros_like(totals)
        counts.scatter_add_(0, ids.masked_fill(~valid, 0).long(), valid.to(counts.dtype))
        counts.add_(block_size - 1).div_(block_size, rounding_mode="floor")
        totals.add_(counts, alpha=block_size)
        # Negative marks separately rounded chunks. Its magnitude is the
        # common row quantum of all launches for this layer and forward.
        blocks = self._blocks[self._count]
        blocks[layer_id] = -math.gcd(blocks[layer_id], block_size)
        self._has_split_layers = True

    def _reduce_chunk(self):
        if self._count == 0:
            return
        message = self._buffer[:self._count]
        counts = self._rows[:self._count]
        if self._valid:
            message[:, -1].copy_(message.new_tensor(self._valid))
        if not self._replicated and self._distributed:
            # For a scattered router each sender contributes different tokens
            # to the same expert. Preserve forward boundaries during the SUM.
            dist.all_reduce(message, group=self._group)
        if self._valid:
            counts.masked_fill_((message[:, -1] < self._min_tokens)[:, None, None], 0)
            self._valid.clear()
        # The standard replicated router already sees the global batch. Taking
        # the executing owner's slots avoids multiplying counts by TP or mixing
        # slightly different router outputs from different copies of the gate.
        slots = self._owned if self._owner_only else slice(0, counts.shape[2])
        owned = counts[:, :, slots]
        self._totals[0, :, slots].add_(owned.sum(dim=0))
        if self._blocks is None:
            if self._observations is not None:
                nonempty = owned.amax(dim=(1, 2)) > 0
                self._observations.append(nonempty[:, None].to(torch.int32))
            tile = self._tile_size
            owned.add_(tile - 1).div_(tile, rounding_mode="floor")
            self._totals[1, :, slots].add_(owned.sum(dim=0), alpha=tile)
        else:
            tiles = counts.new_tensor(self._blocks[:self._count])
            active = owned.amax(dim=2) > 0
            if self._observations is not None:
                observed = tiles.abs().masked_fill_(~active, 0)
                self._observations.append(observed.to(torch.int32))
            if self._has_split_layers:
                # Already rounded and accumulated separately for each launch.
                # The full-forward histogram was retained for the raw counter.
                owned.masked_fill_((tiles < 0).unsqueeze(-1), 0)
                self._has_split_layers = False
            missing = active & (tiles == 0)
            self._totals[1, :, -1].add_(missing.sum(dim=0))
            tiles = tiles.clamp_min_(1).unsqueeze(-1)
            owned.add_(tiles - 1).div_(tiles, rounding_mode="floor").mul_(tiles)
            self._totals[1, :, slots].add_(owned.sum(dim=0))
            for i in range(self._count):
                self._blocks[i] = [0] * counts.shape[1]
        message.zero_()
        self._count = 0

    def flush_counts(self):
        """Drain global raw and padded counts at a common decision or placement boundary."""
        self._reduce_chunk()
        totals = self._totals
        if self._distributed and self._owner_only:
            dist.all_reduce(totals, group=self._group)
        self._totals = torch.zeros_like(totals)
        if self._blocks is not None and totals[1, :, -1].any().item():
            raise RuntimeError("Missing kernel alignment for sampled nonempty physical experts")
        return totals[0, :, :-1], totals[1, :, :-1]

    def flush(self):
        return self.flush_counts()[1]

    def take_window_metadata(self):
        """After flush_counts, return (nonempty forwards, row quantum per layer).

        Zero means no work for this owner and layer on a sampled forward.
        Distinct owners can be active on the same forward: count their union,
        not the sum of rank-local counts. No per-layer host transfer is needed.
        """
        if self._observations is None:
            raise RuntimeError("Window metadata requires track_metadata=True")
        if self._count:
            raise RuntimeError("Call flush_counts() before taking window metadata")
        layers = self._rows.shape[1]
        fixed = [self._tile_size or 1] * layers
        if not self._observations:
            return 0, fixed
        rows = torch.cat(self._observations, dim=0)
        self._observations.clear()
        if self._owner_only and self._distributed:
            world = dist.get_world_size(self._group)
            gathered = rows.new_empty((world * len(rows), rows.shape[1]))
            dist.all_gather_into_tensor(gathered, rows, group=self._group)
        else:
            # A fixed tile and sharded routes already have global histograms.
            gathered = rows
        data = gathered.view(-1, *rows.shape).cpu().numpy()
        sampled = int(data.any(axis=(0, 2)).sum())
        if self._tile_size is not None:
            return sampled, fixed
        quantum = np.gcd.reduce(data, axis=(0, 1))
        return sampled, np.maximum(quantum, 1).tolist()
