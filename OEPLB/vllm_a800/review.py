"""Measure what actually ran. Do not sum eight copies of the same plan."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean


def read_events(folder, rank):
    path = Path(folder) / f"rank{rank}.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if any(row.get("rank") != rank for row in rows):
        raise ValueError("wrong rank in event file")
    return rows


def verify_events(folder, method):
    if method == "identity":
        return {}
    def canonical(rank):
        return [{k:v for k,v in r.items() if k not in ("rank","wall_ns") and not k.endswith("_ms")}
                for r in read_events(folder,rank)]
    events = canonical(0)
    for rank in range(1,8):
        if canonical(rank) != events:
            raise RuntimeError(f"event histories disagree: GPUs 0 and {rank}")
    if sum(row["event"]=="warmup_complete" for row in events) != 1:
        raise RuntimeError("warm-up did not complete on all GPUs")
    if method == "eplb":
        boundaries = [e for e in events if e["event"]=="native_boundary"]
        if not boundaries:
            raise RuntimeError("no native EPLB evaluation, increase the request count")
        return {"native_boundaries":len(boundaries),
                "native_maps_seen":len({e["active_map"] for e in boundaries})}
    if events[0]["event"] != "ready":
        raise RuntimeError("AERO initialization was not observed")
    windows, commits, pending = [], [], None
    active = events[0]["initial_map"]
    for row in events:
        if row['event']=="window":
            if pending or row["active_map"] != active:
                raise RuntimeError("window used an uncommitted placement")
            windows.append(row)
            if row["action"]=="staged":
                pending = row
        elif row["event"]=="commit":
            if (not pending or row["planned_at"] != pending["step"]
                    or row["step"] != pending["step"]+1 or row["swaps"] != pending["planned"]
                    or row["active_map"] != pending["target_map"] or active == row["active_map"]):
                raise RuntimeError("missing or inconsistent stage/commit pair")
            active = row["active_map"]
            commits.append(row)
            pending = None
    if not windows or not any(w["sampled"] for w in windows):
        raise RuntimeError("no complete AERO window with sampled Prefill")
    return dict(windows=len(windows), states=dict(Counter(w["state"] for w in windows)),
                block_sizes=sorted(set(b for w in windows for b in w["block_sizes"])),
                sampled=sum(w["sampled"] for w in windows), planned=sum(w["planned"] for w in windows),
                searches=sum(w["searched"] for w in windows), checks=sum(w["checks"] for w in windows),
                staging_skips=sum(w["action"]=="staging_skipped" for w in windows),
                pending_at_end=pending is not None, commits=len(commits),
                committed_swaps=sum(w["swaps"] for w in commits))


def compare(trials):
    """Compare matched whole streams, including zero-commit runs and regressions."""
    keys = ("model", "workload", "requests", "concurrency", "input_len",
            "output_len", "segment_size", "seed")
    profiles = {tuple(t.get("config", {}).get(k) for k in keys) for t in trials.values()}
    if len(profiles) != 1:
        raise RuntimeError("benchmark configurations differ")
    if len({t["workload_sha256"] for t in trials.values()}) != 1:
        raise RuntimeError("prompt order or contents differ")
    if not all(t["valid"] for t in trials.values()):
        raise RuntimeError("failed request stream")
    ref = trials["identity"]["probe_before"]
    if any(t[k] != ref for t in trials.values() for k in ("probe_before","probe_after")):
        raise RuntimeError("greedy serial probe outputs differ; diagnose before interpreting speed")
    aero = trials["aero"]
    out = {"trials":trials, "committed_during_measurement":aero["events"]["commits"]>0,
           "throughput_gain_pct":{}, "stream_output_matches":{}}
    for method, trial in trials.items():
        if method == "aero":
            continue
        out["throughput_gain_pct"][method] = 100*(aero["requests_per_s"]/trial["requests_per_s"] - 1)
        out["stream_output_matches"][method] = aero["outputs_sha256"] == trial["outputs_sha256"]
    return out


def summarize(blocks):
    """Arithmetic mean of per-block relative differences, separately per workload."""
    result = {}
    for workload in sorted({b["workload"] for b in blocks}):
        rows = [b for b in blocks if b["workload"]==workload]
        result[workload] = dict(
            blocks=len(rows),
            blocks_with_commit=sum(b["committed_during_measurement"] for b in rows),
            blocks_with_output_difference=sum(not all(b["stream_output_matches"].values()) for b in rows),
            mean_paired_gain_pct={m:mean(r["throughput_gain_pct"][m] for r in rows)
                                  for m in rows[0]["throughput_gain_pct"]})
    return result
