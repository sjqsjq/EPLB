"""Evaluate each recorded Qwen plan on the next window's padded load."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .qwen_window_compare import alternative, base, planner, remap, replay
else:
    from qwen_window_compare import alternative, base, planner, remap, replay


def peak_sum(rows, mapping, layout, blocks):
    physical = remap(rows, mapping, layout)
    return int(planner.compute_headroom(physical, 8, blocks).gpu_loads.max(1).sum())


def load_windows(folder):
    paths = sorted((folder / "windows").glob("*.npz"))
    audit = json.loads((folder / "audit.json").read_text())
    if len(paths) != audit["windows"] or len(paths) < 2 or audit["alignment"] != 128:
        raise ValueError("Missing recorded aligned windows")
    if [int(p.stem) for p in paths] != list(range(1, len(paths) + 1)):
        raise ValueError("Nonconsecutive recorded windows")

    windows = []
    for path in paths:
        # Reuse the original replay's input and deterministic decision checks.
        replay(path)
        with np.load(path, allow_pickle=False) as data:
            window = {key: data[key] for key in data.files}
        if not np.all(np.sort(window["mapping"], axis=1) == np.arange(128)):
            raise ValueError("Non-permutation layout")
        windows.append(window)
    if sum(int(w["samples"]) for w in windows) != audit["sampled_forwards"]:
        raise ValueError("Incomplete sampled forwards")

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return windows, digest.hexdigest()


def evaluate(folder):
    windows, digest = load_windows(folder)
    rows = []
    for t, (fit, target) in enumerate(zip(windows, windows[1:]), 1):
        if not np.array_equal(fit["planned"], target["mapping"]):
            raise ValueError(f"Recorded mapping transition differs at {t}")
        old = fit["mapping"]
        schemes = {
            "gap_padded": (base, fit["padded"], fit["blocks"]),
            "max_delta_padded": (alternative, fit["padded"], fit["blocks"]),
            "gap_raw": (base, fit["raw"], 1),
        }
        baseline = peak_sum(target["padded"], target["mapping"], old, target["blocks"])
        for method, (search, counts, blocks) in schemes.items():
            plan = search(counts, old, 8, blocks, 300)
            after = peak_sum(target["padded"], target["mapping"], plan.placement,
                             target["blocks"])
            if method == "gap_padded" and after != peak_sum(
                target["padded"], target["mapping"], target["mapping"], target["blocks"]
            ):
                raise ValueError("Actual next layout and replay placement disagree")
            rows.append(dict(
                fit_window=t, holdout_window=t + 1, method=method,
                fit_forwards=int(fit["samples"]), holdout_forwards=int(target["samples"]),
                planned_pairs=len(plan.swaps), search_steps=plan.steps,
                candidate_checks=plan.checks, baseline_peak_sum=baseline,
                simulated_peak_sum=after, reduction_pct=100 * (baseline - after) / baseline,
            ))
    summaries = []
    for scope, first_window in (("all_pairs", 1), ("exclude_first_fit", 2)):
        for method in schemes:
            selected = [r for r in rows if r["method"] == method and r["fit_window"] >= first_window]
            before = sum(r["baseline_peak_sum"] for r in selected)
            after = sum(r["simulated_peak_sum"] for r in selected)
            summaries.append(dict(
                scope=scope, method=method, pairs=len(selected),
                fit_forwards=sum(r["fit_forwards"] for r in selected),
                holdout_forwards=sum(r["holdout_forwards"] for r in selected),
                planned_pairs=sum(r["planned_pairs"] for r in selected),
                baseline_peak_sum=before, simulated_peak_sum=after,
                reduction_pct=100 * (before - after) / before,
                improved=sum(r["simulated_peak_sum"] < r["baseline_peak_sum"] for r in selected),
                unchanged=sum(r["simulated_peak_sum"] == r["baseline_peak_sum"] for r in selected),
                worse=sum(r["simulated_peak_sum"] > r["baseline_peak_sum"] for r in selected),
                min_reduction_pct=min(r["reduction_pct"] for r in selected),
                max_reduction_pct=max(r["reduction_pct"] for r in selected),
            ))
    return rows, summaries, digest


def write_table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows, summaries, digest = evaluate(args.folder)
    args.out.mkdir(parents=True, exist_ok=False)
    write_table(args.out / "windows.csv", rows)
    write_table(args.out / "summary.csv", summaries)
    print("window snapshots SHA-256", digest)
    for row in summaries:
        print(row)
