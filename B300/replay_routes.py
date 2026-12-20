#!/usr/bin/env python3
"""Offline EP8 planner replay on a real native-server Prefill trace, without a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .models import MODELS
else:
    from models import MODELS
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OEPLB"))
from src.paper_planner import build_swap_plan, compute_headroom


def _integers(value, shape, minimum=0):
    a = np.asarray(value)
    if (a.shape != shape or a.dtype.kind not in "iu" or (a < minimum).any()
            or (a > 2**31 - 1).any()):
        raise ValueError(f"expected integers >= {minimum} with shape {shape}")
    return a.astype(np.int64, copy=False)


def _metrics(rows, placement, blocks):
    per_slot = np.take_along_axis(rows, placement, axis=1)
    h = compute_headroom(per_slot, 8, blocks)
    return {"worst_layer_ratio": float(h.ratios.max()),
            "sum_layer_peaks": int(h.gpu_loads.max(axis=1).sum()),
            "normalized_headroom": float(h.normalized)}


def replay(path, budget=300, fit_forwards=None, token_proxy=False):
    """Plan once on the initial window. Never optimize on later holdout forwards."""
    if budget < 1 or (fit_forwards is not None and fit_forwards < 1):
        raise ValueError("budget and fit-forwards must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        first = fp.readline()
        digest.update(first)
        meta = json.loads(first)
        if not isinstance(meta, dict) or meta.get("model_id") not in ("v3", "v41flash", "glm53"):
            raise ValueError("expected native v3, v41flash or glm53 trace metadata")
        spec = MODELS[meta["model_id"]]
        if (meta.get("ep") != 8 or meta.get("source") != "native_prefill"
                or meta.get("unreplicated") is not True
                or meta.get("fixed_placement") is not True):
            raise ValueError("need native Prefill data, EP8, one fixed slot per routed expert")
        if not all(isinstance(meta.get(k), str) and meta[k].strip()
                   for k in ("capture_id", "model_revision", "runtime_revision")):
            raise ValueError("missing capture_id, model_revision, or runtime_revision")
        if not token_proxy and not str(meta.get("alignment_source") or "").strip():
            raise ValueError("document actual measured kernel row alignment or use --token-proxy")
        shape = (spec.moe_layers, spec.experts)
        layer_ids = list(range(spec.dense_layers, spec.layers))
        frozen = meta.get("hash_layers")
        if (not isinstance(frozen, list) or any(type(i) is not int or i not in layer_ids
                                                for i in frozen)
                or len(set(frozen)) != len(frozen) or len(frozen) == len(layer_ids)):
            raise ValueError("hash_layers must list the actual frozen routed layer IDs")
        active = [i for i, layer in enumerate(layer_ids) if layer not in frozen]
        placement = meta.get("physical_to_logical")
        if placement == "identity":
            placement = np.tile(np.arange(spec.experts), (spec.moe_layers, 1))
        else:
            placement = _integers(placement, shape)
            if not np.all(np.sort(placement, axis=1) == np.arange(spec.experts)):
                raise ValueError("physical_to_logical is not a permutation per layer")
        totals = np.zeros((2,) + shape, dtype=np.int64)
        quantum = np.zeros((2, shape[0]), dtype=np.int64)
        count = [0, 0]
        last = -1
        for index, line in enumerate(fp):
            digest.update(line)
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError("each forward must be a single JSON object")
            fid, tokens = item.get("forward_id"), item.get("tokens")
            if type(fid) is not int or fid <= last or type(tokens) is not int or not 0 < tokens < 2**31:
                raise ValueError(f"line {index+2}: expected increasing forward_id and positive tokens")
            last = fid
            counts = _integers(item.get("counts"), shape)
            if (counts > tokens).any() or not np.all(counts.sum(axis=1) == tokens * spec.top_k):
                raise ValueError(f"forward {fid}: inconsistent top-k counts, check EP reduction and shared experts")
            tile = 1 if token_proxy else item.get("block_rows")
            if type(tile) is int:
                tile = [tile] * len(layer_ids)
            b = _integers(tile, (len(layer_ids),), 1)
            if (b > 65536).any():
                raise ValueError("implausible row alignment")
            part = int(fit_forwards is not None and index >= fit_forwards)
            # Align each expert on each execution before summing across forwards.
            totals[part] += ((counts + b[:, None] - 1) // b[:, None]) * b[:, None]
            quantum[part] = np.gcd(quantum[part], b)
            count[part] += 1
    if not count[0] or (fit_forwards is not None and not count[1]):
        raise ValueError("empty recording or missing holdout forwards")
    plan = build_swap_plan(np.take_along_axis(totals[0, active], placement[active], axis=1),
                           placement[active], 8, quantum[0, active], budget)
    proposed = placement.copy()
    proposed[active] = plan.placement
    out = {"scope": "offline_planner_only", "ep": 8, "trace_sha256": digest.hexdigest(),
           "model_id": meta["model_id"], "capture_id": meta["capture_id"],
           "model_revision": meta["model_revision"], "runtime_revision": meta["runtime_revision"],
           "metric": "token_proxy" if token_proxy else "padded_rows",
           "alignment_source": None if token_proxy else meta["alignment_source"],
           "frozen_hash_layers": frozen, "budget": budget, "search_steps": plan.steps,
           "candidate_checks": plan.checks, "planned_swaps": len(plan.swaps),
           "modified_layers": sorted({layer_ids[active[s.layer_id]] for s in plan.swaps})}
    for i, name in enumerate(("fit", "holdout")):
        if not count[i]:
            continue
        before = _metrics(totals[i], placement, quantum[i])
        after = _metrics(totals[i], proposed, quantum[i])
        out[name] = {"forwards": count[i], "before": before, "simulated_after": after,
                     "peak_sum_reduction_pct": 100 * (1 - after["sum_layer_peaks"] / before["sum_layer_peaks"])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fit-forwards", type=int, help="reserve subsequent forwards as holdout")
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--token-proxy", action="store_true", help="raw counts only, no padded-work claim")
    args = p.parse_args()
    result = replay(args.input, args.budget, args.fit_forwards, args.token_proxy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"offline_planner_only {result['metric']} planned_swaps={result['planned_swaps']} -> {args.output}")


if __name__ == "__main__":
    main()
