"""AERO's single-copy padded-work bound and bounded skew-aware planner.

Both inputs are indexed by layer and *current physical slot*. Each GPU owns
one contiguous group of slots. Only the local simulation changes during search.
"""

import heapq
from typing import List, NamedTuple

import numpy as np

from .rebalancer import SwapOp


class Headroom(NamedTuple):
    gpu_loads: np.ndarray
    lower_bounds: np.ndarray
    delta: np.ndarray
    normalized: float
    ratios: np.ndarray
    remaining_blocks: np.ndarray
    eligible: np.ndarray


class SwapPlan(NamedTuple):
    placement: np.ndarray
    swaps: List[SwapOp]
    steps: int
    checks: int


def _block_sizes(block_size, layers):
    sizes = np.broadcast_to(np.asarray(block_size), (layers,))
    if sizes.dtype.kind not in "iu" or (sizes <= 0).any():
        raise ValueError("block_size must be a positive integer or one per layer")
    return sizes.astype(np.int64, copy=False)


def compute_headroom(padded_rows, num_ranks, block_size) -> Headroom:
    """Summarize §4.3 headroom and §4.4 eligibility; empty layers cannot compete."""
    rows = np.asarray(padded_rows)
    if (rows.ndim != 2 or not rows.shape[1]
            or not isinstance(num_ranks, (int, np.integer)) or num_ranks < 1
            or rows.shape[1] % num_ranks):
        raise ValueError("expected [layers, slots] with equal slots per GPU")
    if rows.dtype.kind not in "iu" or (rows < 0).any():
        raise ValueError("padded rows must be nonnegative integer counts")
    layers, slots = rows.shape
    blocks = _block_sizes(block_size, layers)
    gpu = rows.reshape(layers, num_ranks, slots // num_ranks).sum(axis=2, dtype=np.int64)
    totals = gpu.sum(axis=1)
    peak = gpu.max(axis=1)
    # Keep the fractional mean exact until after flooring the block count.
    lower_scaled = np.maximum(totals, num_ranks * rows.max(axis=1).astype(np.int64))
    delta_scaled = num_ranks * peak - lower_scaled
    remaining = delta_scaled // (num_ranks * blocks)
    ratios = np.divide(num_ranks * peak, totals, out=np.zeros(layers), where=totals > 0)
    total = int(totals.sum())
    normalized = int(delta_scaled.sum()) / (num_ranks * total) if total else 0.0
    return Headroom(gpu, lower_scaled / num_ranks, delta_scaled / num_ranks,
                    normalized, ratios, remaining, remaining > 1)


def _first_improvement(rows, loads, block):
    """Return the first whole-layer improvement, plus full-layer checks made."""
    width = len(rows) // len(loads)
    order = sorted(range(len(loads)), key=loads.__getitem__)
    heavy = order[-1]
    peak = loads[heavy]
    # Only a swap out of a unique maximum can lower the layer peak. The
    # second-highest GPU either stays unchanged or receives more work.
    if len(order) < 2 or loads[order[-2]] > peak - block:
        return None, 0
    heavy_slots = range(heavy * width, (heavy + 1) * width)
    hottest = max(heavy_slots, key=rows.__getitem__)
    checks = 0
    for light in order[:-1]:
        gap = peak - loads[light]
        light_slots = range(light * width, (light + 1) * width)
        b = min(light_slots, key=rows.__getitem__)
        if rows[hottest] <= rows[b]:
            continue
        a = hottest
        if rows[a] > gap:
            # Compare twice the transfer with the gap to avoid rounding.
            a = min((s for s in heavy_slots if rows[s] > rows[b]),
                    key=lambda s: abs(2 * (rows[s] - rows[b]) - gap))
        transfer = rows[a] - rows[b]
        checks += 1
        new_peak = max(peak - transfer, loads[light] + transfer, loads[order[-2]])
        if new_peak <= peak - block:
            return (a, b, transfer, new_peak), checks
    return None, checks


def build_swap_plan(padded_rows, physical_to_logical_map, num_ranks, block_size,
                    budget=300) -> SwapPlan:
    """Plan at most one ordered exchange per step, counting failed steps too.

    A slot may be used again. SwapOp logical IDs refer to the simulated
    placement immediately before that swap, not to the original mapping.
    """
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("search budget must be a nonnegative integer")
    stats = compute_headroom(padded_rows, num_ranks, block_size)
    rows = np.asarray(padded_rows).tolist()
    mapping = np.asarray(physical_to_logical_map)
    if (mapping.shape != np.shape(padded_rows) or mapping.dtype.kind not in "iu"
            or (mapping < 0).any() or (mapping >= mapping.shape[1]).any()):
        raise ValueError("expected one logical expert ID per physical slot")
    seen = np.zeros(mapping.shape, dtype=bool)
    seen[np.arange(len(rows))[:, None], mapping] = True
    if not seen.all():
        raise ValueError("each layer must contain exactly one slot per logical expert")
    placement = mapping.copy()
    width = mapping.shape[1] // num_ranks
    sizes = _block_sizes(block_size, len(rows)).tolist()
    gpu = stats.gpu_loads.tolist()
    totals = [sum(loads) for loads in gpu]
    queue = [(-float(stats.ratios[layer]), int(layer)) for layer in np.flatnonzero(stats.eligible)]
    heapq.heapify(queue)
    swaps = []
    steps = checks = 0
    while queue and steps < budget:
        neg_ratio, layer = heapq.heappop(queue)
        steps += 1
        loads, work, ids = gpu[layer], rows[layer], placement[layer]
        block = sizes[layer]
        candidate, count = _first_improvement(work, loads, block)
        checks += count
        if candidate is None:
            continue
        a, b, transfer, peak = candidate
        heavy, light = a // width, b // width
        swaps.append(SwapOp(layer, a, b, heavy, light, int(ids[a]), int(ids[b]), -neg_ratio))
        ids[a], ids[b] = ids[b], ids[a]
        work[a], work[b] = work[b], work[a]
        loads[heavy] -= transfer
        loads[light] += transfer
        # The mean and largest expert load are invariant under swaps.
        if peak - stats.lower_bounds[layer] >= 2 * block:
            heapq.heappush(queue, (-peak * num_ranks / totals[layer], layer))
    return SwapPlan(placement, swaps, steps, checks)
