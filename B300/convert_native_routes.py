"""Convert per-pass native recorder dumps from a verified DP8/EP8 fixed placement."""
import argparse
import json
import os
from pathlib import Path

import torch

if __package__:
    from .models import MODELS
else:
    from models import MODELS


def convert(dumps, output, model_id, capture_id, revision, runtime, hash_layers):
    spec = MODELS[model_id]
    records = {}
    placement = None
    expected_ids = torch.arange(spec.experts).expand(spec.layers, -1)
    for path in dumps:
        dump = torch.load(path, map_location="cpu", weights_only=True)
        mapping = dump["last_physical_to_logical_map"].long()
        if mapping.shape != expected_ids.shape or not torch.equal(mapping.sort(dim=1).values, expected_ids):
            raise ValueError("each layer must have exactly one physical slot per routed expert")
        if placement is None:
            placement = mapping
        elif not torch.equal(placement, mapping):
            raise ValueError("rank placements disagree")
        rows = dump["records"]
        if not rows:
            raise ValueError("empty rank recording")
        rank, last = rows[0]["rank"], -1
        if rank in records or rank not in range(8):
            raise ValueError("need exactly one recording per EP rank")
        records[rank] = {}
        for row in rows:
            fid = row["forward_pass_id"]
            if row["rank"] != rank or type(fid) is not int or fid <= last or row["gatherer_key"] != "primary":
                raise ValueError("unexpected or duplicate rank/forward/gatherer")
            records[rank][fid] = row
            last = fid
    if set(records) != set(range(8)) or any(list(r) != list(records[0]) for r in records.values()):
        raise ValueError("forward IDs must align across all eight ranks")
    meta = dict(model_id=model_id, capture_id=capture_id, model_revision=revision,
                runtime_revision=runtime, source="native_prefill", ep=8,
                unreplicated=True, fixed_placement=True, hash_layers=hash_layers,
                physical_to_logical="identity" if torch.equal(placement, expected_ids) else
                placement[spec.dense_layers:].tolist())
    kept = omitted = total_tokens = 0
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    if output.exists():
        raise FileExistsError(output)
    with partial.open("x") as stream:
        print(json.dumps(meta), file=stream)
        for fid in records[0]:
            batch = [records[rank][fid] for rank in range(8)]
            if any(row["capture_mode"] not in ("EXTEND", "IDLE") for row in batch):
                omitted += 1
                continue
            counts = torch.zeros_like(placement)
            tokens = 0
            for row in batch:
                local_tokens = row["capture_tokens"]
                local_counts = row["global_physical_count"].long()
                if (type(local_tokens) is not int or local_tokens < 0
                        or (row["capture_mode"] == "IDLE" and local_tokens != 0)
                        or (row["capture_mode"] == "EXTEND" and row["capture_extend_tokens"] != local_tokens)
                        or local_counts.shape != placement.shape or (local_counts < 0).any()
                        or (local_counts > local_tokens).any() or local_counts[:spec.dense_layers].any()
                        or not torch.all(local_counts[spec.dense_layers:].sum(dim=1) == local_tokens * spec.top_k)):
                    raise ValueError(f"invalid pure Prefill count/metadata at forward {fid}, rank {row['rank']}")
                counts.add_(local_counts)
                tokens += local_tokens
            if not tokens:
                omitted += 1
                continue
            logical = torch.zeros_like(counts).scatter_(1, placement, counts)
            print(json.dumps(dict(forward_id=fid, tokens=tokens,
                                  counts=logical[spec.dense_layers:].tolist())), file=stream)
            kept += 1
            total_tokens += tokens
    if not kept:
        raise ValueError("no valid pure Prefill forwards")
    os.link(partial, output)
    partial.unlink()
    return dict(forwards=kept, omitted_forwards=omitted, tokens=total_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=("v3", "v41flash", "glm53"), required=True)
    parser.add_argument("--capture-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--hash-layers", type=int, nargs="*", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("dumps", type=Path, nargs=8)
    args = parser.parse_args()
    print(json.dumps(convert(args.dumps, args.output, args.model_id, args.capture_id,
                             args.revision, args.runtime, args.hash_layers)))


if __name__ == "__main__":
    main()
