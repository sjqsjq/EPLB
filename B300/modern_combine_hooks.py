"""Probe-only operand capture for the first changed MoE layer."""
import os
from pathlib import Path

import torch

root = Path(os.environ["B300_LAYOUT_DIR"])
target = int(os.environ["B300_LAYER"])
layer = None
stage = None


def start(batch):
    global stage, layer, rank, routed
    flag = root / "phase"
    routed = None
    layer = int(os.environ["B300_FIRST_MOE"]) - 1
    stage = flag.read_text() if flag.exists() and batch.is_extend_in_batch else None
    if stage:
        rank = torch.distributed.get_rank()


def route(i):
    global routed
    if stage:
        routed = i


def inputs(hidden, ids, gate):
    global layer, routed
    if not stage:
        return
    # Empty attention ranks still dispatch and evaluate other ranks' tokens.
    layer += 1
    if (rank == 0 or routed is not None) and routed != layer:
        raise RuntimeError(f"Router and dispatch order differ at {layer}")
    routed = None
    if layer == target and rank == 0:
        torch.save((ids.cpu(), gate.cpu()), root / f"{stage}.0.route.pt")
        torch.save(hidden.cpu(), root / f"{stage}.0.hidden.pt")


def local(rows, ids, weights, index, partial):
    global operands
    if stage and layer == target:
        valid = ids >= 0
        active = rows.index_select(0, index[valid].long())
        operands = (ids.cpu(), weights.cpu(), active.cpu(), partial.cpu())


def combined(out):
    if stage and layer == target:
        path = root / f"{stage}.{rank}.combine.pt"
        with path.open("xb") as f:
            torch.save((*operands, out.cpu()), f)


def finish():
    if stage and layer != int(os.environ["B300_LAST_MOE"]):
        raise RuntimeError("Missing MoE dispatch")
