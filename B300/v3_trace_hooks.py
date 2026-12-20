"""Read-only V3 diagnostic, copied into a disposable legacy runtime by v3_trace."""
import hashlib
import json
import os
from pathlib import Path

import torch
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

root = Path(os.environ["V3_TRACE_DIR"])
stage = None
rank = None
placement = None
layer = None
record = None
operands = None


def digest(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def begin(controller, batch):
    global stage, rank, placement
    flag = root / "probe"
    stage = flag.read_text() if flag.exists() else None
    if stage is None:
        return False
    # Overlap scheduling may execute a speculative next step for a one-token
    # response. Only the global extend pass is the fixed 1024-token probe.
    if not batch.is_extend_in_batch:
        if torch.distributed.get_rank() == 0:
            with (root / "additional.jsonl").open("a") as f:
                print(json.dumps(dict(stage=stage, mode=str(batch.forward_mode),
                                      tokens=batch.global_num_tokens_cpu)), file=f)
        stage = None
        return True
    if list(batch.global_num_tokens_cpu) != [1024] + [0] * 7:
        raise ValueError(f"unexpected DP layout {batch.global_num_tokens_cpu}")
    if controller is not None:
        controller.finish_pending_migration()
    rank = torch.distributed.get_rank()
    placement = get_global_expert_location_metadata().physical_to_logical_map_cpu.long().clone()
    if placement.shape != (61, 256) or not torch.equal(
        placement.sort().values, torch.arange(256).expand_as(placement)
    ):
        raise ValueError("expected V3 EP8 without replicas")
    path = root / f"{stage}.{rank}.json"
    with path.open("x") as f:
        json.dump({"physical_to_logical_map": placement.tolist()}, f)
    return True


def route(i, hidden, topk):
    global layer, record
    if not stage or not stage.endswith("-512"):
        return
    layer = i
    ids = topk.topk_ids.cpu().long()
    if ids.numel() and (ids.min() < 0 or ids.max() >= 256):
        raise ValueError("unexpected padded expert in fixed probe")
    if layer == 3 and rank == 0:
        torch.save((ids, topk.topk_weights.cpu()), root / f"{stage}.0.route.pt")
    record = dict(layer=i, rank=rank, shape=list(hidden.shape), inputs=digest(hidden),
                  routes=digest(placement[i, ids]), weights=digest(topk.topk_weights))


def experts(hidden, ids, index, weights):
    global operands
    if not stage or not stage.endswith("-512"):
        return
    # DeepEP normal receives rank-local ids. Ignore invalid routes and DeepGEMM padding.
    ids, index = ids.cpu().long(), index.cpu().long()
    valid = ids >= 0
    if valid.any() and (ids.max() >= 32 or index[valid].min() < 0 or index[valid].max() >= len(hidden)):
        raise ValueError("invalid EP8 scatter")
    rows = hidden.detach().cpu()
    traces = {}
    for j in ids[valid].unique().tolist():
        logical = int(placement[layer, rank * 32 + j])
        selected = rows.index_select(0, index[ids == j])
        traces[logical] = [len(selected), digest(selected)]
    record["experts"] = traces
    if layer == 3:
        operands = ids, weights.cpu(), rows.index_select(0, index[valid])


def combine(before, after):
    if not stage or not stage.endswith("-512"):
        return
    if layer == 3:
        torch.save((*operands, before.cpu(), after.cpu()), root / f"{stage}.{rank}.combine.pt")
    record.update(partial=digest(before), combined=digest(after),
                  partial_shape=list(before.shape), combined_shape=list(after.shape))
    with (root / f"{stage}.{rank}.jsonl").open("a") as f:
        print(json.dumps(record), file=f)
