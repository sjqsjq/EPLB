"""Pure window arithmetic shared by the vLLM worker and CPU tests."""
from __future__ import annotations

import numpy as np

from OEPLB.src.paper_planner import build_swap_plan, compute_headroom
from OEPLB.src.paper_scheduler import PaperScheduler


def prompt_mask(scheduled, computed, prompt):
    """Select only prompt rows, including partial requests and mixed forwards."""
    lengths, done, target = (np.asarray(a, dtype=np.int64)
                             for a in (scheduled, computed, prompt))
    if (lengths.ndim != 1 or not (lengths.shape == done.shape == target.shape)
            or np.any(lengths < 0) or np.any(done < 0) or np.any(target < 0)):
        raise ValueError("invalid request metadata")
    pre = np.clip(target - done, 0, lengths)
    n = int(pre.sum())
    if n == 0 or n == int(lengths.sum()):
        return n, None
    starts = np.cumsum(lengths) - lengths
    return n, np.arange(lengths.sum()) < np.repeat(starts + pre, lengths)


def sample_turn(step, interval):
    group, pos = divmod(step, interval)
    return pos == group % interval


def aggregate(counts, blocks, placements, current, n_tokens, top_k):
    """Round per expert per pass, then project historical work onto today's slots."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 3 or counts.shape[1:] != current.shape:
        raise ValueError("invalid recorded counts")
    if len(counts) == 0:
        return np.zeros_like(current), np.zeros_like(current), np.ones(len(current), int)
    b = np.asarray(blocks, dtype=np.int64)
    if b.shape != counts.shape[:2] or np.any(b <= 0):
        raise ValueError("missing Triton block sizes")
    expected = np.asarray(n_tokens, dtype=np.int64)[:, None] * top_k
    if not np.all(counts.sum(-1) == expected) or (counts < 0).any():
        raise RuntimeError("bad per-layer token count: check EP ownership, masks and top-k")
    q = (counts + b[:, :, None] - 1) // b[:, :, None] * b[:, :, None]
    logical = np.zeros_like(current)
    padded = np.zeros_like(current)
    if len(placements) != len(counts):
        raise ValueError("missing placement history")
    layers = np.arange(len(current))[:, None]
    for c, work, mapping in zip(counts, q, placements):
        logical[layers, mapping] += c
        padded[layers, mapping] += work
    return logical, padded[layers, current], np.gcd.reduce(b, axis=0)


def plan_window(schedule: PaperScheduler, current, raw, work, blocks, samples,
                world, budget):
    stats = compute_headroom(work, world, blocks)
    decision = schedule.evaluate(raw, stats.normalized, samples)
    plan = None
    if decision.should_plan and stats.eligible.any():
        plan = build_swap_plan(work, current, world, blocks, budget)
    info = dict(state=decision.state, d=decision.demand_change, headroom=stats.normalized,
                eligible_layers=int(stats.eligible.sum()), sampled=samples,
                worst_ratio=float(stats.ratios.max()), next_interval=schedule.sample_interval,
                next_window=schedule.window_size, searched=plan is not None,
                checks=plan.checks if plan else 0, steps=plan.steps if plan else 0,
                planned=len(plan.swaps) if plan else 0)
    if plan and plan.swaps:
        new_work = np.take_along_axis(work, np.argsort(current, axis=1), axis=1)
        new_work = np.take_along_axis(new_work, plan.placement, axis=1)
        updated = compute_headroom(new_work, world, blocks)
        if (updated.delta > stats.delta).any():
            raise RuntimeError("planned a regression in the current window")
        info["simulated_worst_ratio"] = float(updated.ratios.max())
        info["changed_slots"] = int(np.count_nonzero(current != plan.placement))
    return info, plan
