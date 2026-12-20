"""Recompute V3's first MoE reduction from private rank-local operands on CPU."""
import json
from pathlib import Path
import sys


def check_arm(folder, arm):
    import torch
    def load(kind, rank):
        return torch.load(folder / f"{arm}-512.{rank}.{kind}.pt", map_location="cpu", weights_only=True)

    return reconstruct(load, 8, 32, 7168)


def reconstruct(load, topk, slots, width):
    import torch
    physical, gate = load("route", 0)
    if physical.shape != (1024, topk) or gate.shape != physical.shape or gate.dtype != torch.float32:
        raise ValueError("expected 1024-token route and FP32 gate")
    observers = torch.zeros(1024, topk, dtype=torch.int)
    canonical = torch.empty((1024, topk, width), dtype=torch.bfloat16)
    fp32 = torch.zeros((1024, width), dtype=torch.float32)
    bf16 = torch.zeros_like(fp32)
    local_mismatch = 0
    for r in range(8):
        ids, weights, active, partial, after = load("combine", r)
        if r == 0:
            actual = after
        mask = physical // slots == r
        row = mask.any(dim=1).nonzero().flatten()
        if not torch.equal(ids, torch.where(mask, physical % slots, -1)[row]):
            raise ValueError(f"dispatch row order differs on rank {r}")
        valid = ids >= 0
        if not torch.equal(weights[valid], gate[row][valid]):
            raise ValueError("received weights differ")
        if active.shape != (int(valid.sum()), width) or active.dtype != torch.bfloat16:
            raise ValueError("expert result shape or dtype mismatch")
        canonical[mask] = active
        observers += mask
        tmp = torch.zeros((len(row), topk, width), dtype=torch.bfloat16)
        tmp[valid] = active
        summed = torch.zeros_like(partial, dtype=torch.float32)
        for k in range(topk):
            # Product of FP32 and BF16 fits FP64 before rounding the fused sum.
            summed = (summed.double() + tmp[:, k].double() * gate[row, k, None].double()).float()
        local_mismatch += int((summed.bfloat16() != partial).sum())
        fp32[row] += summed
        bf16[row] += partial.float()
    if not torch.all(observers == 1) or not torch.isfinite(canonical).all():
        raise ValueError("incomplete expert coverage or nonfinite values")
    if actual.shape != (1024, width) or actual.dtype != torch.bfloat16:
        raise ValueError("unexpected combine shape or dtype")
    return (canonical, gate, actual, fp32.bfloat16(), bf16.bfloat16(),
            dict(local_mismatch=local_mismatch,
                 combine_mismatch=int((bf16.bfloat16() != actual).sum()),
                 elements=actual.numel()))


def report(folder):
    import torch
    torch.set_num_threads(4)
    original = check_arm(folder, "original")
    result = {"original": original[-1]}
    for arm in ("repeat", "online", "direct"):
        current = check_arm(folder, arm)
        result[arm] = dict(current[-1])
        for key, a, b in zip(("expert", "gate", "actual", "fp32_partial", "bf16_partial"),
                             original, current):
            if not isinstance(a, torch.Tensor):
                raise TypeError(key)
            result[arm][key+"_diff_vs_original"] = int((a != b).sum())
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
