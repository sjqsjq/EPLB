"""Replay real aligned windows with one change to candidate choice or row metric."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from types import FunctionType

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"OEPLB"))
from src import paper_planner as planner


def max_delta(rows, loads, block):
    """Keep the whole-layer acceptance rule but always use hottest minus coldest."""
    width = len(rows) // len(loads)
    order = sorted(range(len(loads)), key=loads.__getitem__)
    heavy = order[-1]
    peak = loads[heavy]
    if len(order) < 2 or loads[order[-2]] > peak - block:
        return None, 0
    a = max(range(heavy * width, (heavy + 1) * width), key=rows.__getitem__)
    checks = 0
    for light in order[:-1]:
        b = min(range(light * width, (light + 1) * width), key=rows.__getitem__)
        transfer = rows[a] - rows[b]
        if transfer <= 0:
            continue
        checks += 1
        new_peak = max(peak - transfer, loads[light] + transfer, loads[order[-2]])
        if new_peak <= peak - block:
            return (a, b, transfer, new_peak), checks
    return None, checks


# An isolated function namespace keeps the original planner untouched.
base = planner.build_swap_plan
alternative = FunctionType(base.__code__, dict(base.__globals__, _first_improvement=max_delta),
                           "max_delta_plan", base.__defaults__)


def remap(rows, mapping, new):
    index = np.take_along_axis(np.argsort(mapping, axis=1),new,axis=1)
    return np.take_along_axis(rows,index,axis=1)


def replay(path):
    with np.load(path,allow_pickle=False) as data:
        raw, padded, mapping, blocks = [data[k] for k in ("raw","padded","mapping","blocks")]
        if any(x.shape != (94,128) for x in (raw,padded,mapping)) or not np.all(blocks==128):
            raise ValueError("Wrong dimensions or alignment")
        if any(not np.isfinite(x).all() or not (x==x.astype(np.int64)).all() for x in (raw,padded)):
            raise ValueError("Non-integral counts")
        raw, padded = raw.astype(np.int64), padded.astype(np.int64)
        samples = int(data["samples"])
        if (not (raw.sum(1)==raw.sum(1)[0]).all() or raw.sum(1)[0]%8 or raw.sum(1)[0]<=0 or
            (padded<raw).any() or (padded%128).any() or ((padded-raw)>127*samples).any()):
            raise ValueError("Invalid paired route and padding statistics")
        observed = (int(data["steps"]), int(data["checks"]), data["planned"])
    trials = {"gap_padded":(base,padded,blocks), "max_delta_padded":(alternative,padded,blocks),
              "gap_raw":(base,raw,1)}
    results = {}
    timings = {key:[] for key in trials}
    keys = list(trials)
    for j in range(7):
        for key in keys[j%3:]+keys[:j%3]:
            method, x, b = trials[key]
            start = time.perf_counter_ns()
            plan = method(x,mapping,8,b,300)
            elapsed = (time.perf_counter_ns()-start)/1e6
            if j:
                timings[key].append(elapsed)
            if key in results and not np.array_equal(plan.placement,results[key].placement):
                raise ValueError("Unstable replay")
            results[key] = plan
    same = results["gap_padded"]
    if (same.steps,same.checks) != observed[:2] or not np.array_equal(same.placement,observed[2]):
        raise ValueError("Original decision does not reproduce")
    rows = []
    initial = planner.compute_headroom(padded,8,blocks)
    for key, plan in results.items():
        actual = remap(padded,mapping,plan.placement)
        residual = planner.compute_headroom(actual,8,blocks)
        rows.append(dict(window=int(path.stem),method=key,forwards=samples,
                         tokens=int(raw.sum(1)[0]//8),steps=plan.steps,checks=plan.checks,
                         planned_pairs=len(plan.swaps),cpu_median_ms=statistics.median(timings[key]),
                         original_worst_ratio=initial.ratios.max(),residual_worst_ratio=residual.ratios.max(),
                         original_peak_sum=int(initial.gpu_loads.max(1).sum()),
                         residual_peak_sum=int(residual.gpu_loads.max(1).sum()),
                         residual_headroom=residual.normalized))
    return rows,remap(raw,mapping,np.broadcast_to(np.arange(128),raw.shape))


def main(folder):
    records = []
    profile = np.zeros((94,128),dtype=np.int64)
    paths = sorted((folder/"windows").glob("*.npz"))
    audit = json.loads((folder/"audit.json").read_text())
    if not paths or len(paths)!=audit["windows"] or audit["alignment"]!=128:
        raise ValueError("Incomplete window series")
    for path in paths:
        rows, logical = replay(path)
        records.extend(rows)
        profile += logical
    if sum(x["forwards"] for x in records[::3]) != audit["sampled_forwards"]:
        raise ValueError("Incomplete sampled forwards")
    np.save(folder/"profile.npy", profile)
    print("profile",hashlib.sha256(profile.tobytes()).hexdigest())
    with (folder/"windows.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary = []
    for key in dict.fromkeys(r["method"] for r in records):
        rows = [r for r in records if r["method"]==key]
        result = dict(method=key,windows=len(rows))
        for field in ("forwards","tokens","steps","checks","planned_pairs","original_peak_sum","residual_peak_sum"):
            result[field] = sum(row[field] for row in rows)
        for field in ("cpu_median_ms","original_worst_ratio","residual_worst_ratio","residual_headroom"):
            result["mean_"+field] = statistics.mean(row[field] for row in rows)
        result["max_residual_worst_ratio"] = max(row["residual_worst_ratio"] for row in rows)
        print(result)
        summary.append(result)
    with (folder/"summary.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=summary[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
