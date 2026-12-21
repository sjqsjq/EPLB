"""Compare ordered equal-length swap prefixes on the next recorded window."""
import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .qwen_window_holdout import alternative, base, load_windows, peak_sum, write_table
else:
    from qwen_window_holdout import alternative, base, load_windows, peak_sum, write_table


def prefix_layout(mapping, plan, length):
    """Replay accepted swaps in order, checking the logical IDs before each."""
    if not 0 <= length <= len(plan.swaps):
        raise ValueError("Invalid prefix length")
    placement = mapping.copy()
    for swap in plan.swaps[:length]:
        layer, a, b = swap.layer_id, swap.phys_slot_a, swap.phys_slot_b
        if (a // 16 != swap.rank_a or b // 16 != swap.rank_b
                or swap.rank_a == swap.rank_b
                or placement[layer, a] != swap.logical_a
                or placement[layer, b] != swap.logical_b):
            raise ValueError("Swap sequence does not describe the current layout")
        placement[layer, a], placement[layer, b] = placement[layer, b], placement[layer, a]
    return placement


def evaluate(folder, reference):
    windows, digest = load_windows(folder)
    with reference.open() as stream:
        records = {(int(r["fit_window"]), r["method"]): r for r in csv.DictReader(stream)}
    rows = []
    for t, (fit, target) in enumerate(zip(windows, windows[1:]), 1):
        old = fit["mapping"]
        if not np.array_equal(fit["planned"], target["mapping"]):
            raise ValueError(f"Recorded mapping transition differs at {t}")
        plans = {
            "gap_padded": base(fit["padded"], old, 8, fit["blocks"], 300),
            "max_delta_padded": alternative(fit["padded"], old, 8, fit["blocks"], 300),
        }
        count = min(len(plan.swaps) for plan in plans.values())
        baseline = peak_sum(target["padded"], target["mapping"], old, target["blocks"])
        for method, plan in plans.items():
            full = prefix_layout(old, plan, len(plan.swaps))
            if not np.array_equal(full, plan.placement):
                raise ValueError("Full ordered replay disagrees with planner")
            full_peak = peak_sum(target["padded"], target["mapping"], full, target["blocks"])
            expected = records[t, method]
            metrics = (len(plan.swaps), plan.steps, plan.checks, baseline, full_peak)
            keys = ("planned_pairs", "search_steps", "candidate_checks",
                    "baseline_peak_sum", "simulated_peak_sum")
            if metrics != tuple(int(expected[key]) for key in keys):
                raise ValueError("Full plan disagrees with archived holdout")
            prefix = prefix_layout(old, plan, count)
            after = peak_sum(target["padded"], target["mapping"], prefix, target["blocks"])
            # Independently accumulate by logical ID and then by physical rank.
            logical = np.empty_like(target["padded"])
            np.put_along_axis(logical, target["mapping"], target["padded"], axis=1)
            direct = np.take_along_axis(logical, prefix, axis=1)
            if after != int(direct.reshape(94, 8, 16).sum(2).max(1).sum()):
                raise ValueError("Independent holdout peak calculation differs")
            rows.append(dict(
                fit_window=t, holdout_window=t + 1, method=method,
                fit_forwards=int(fit["samples"]), holdout_forwards=int(target["samples"]),
                full_planned_pairs=len(plan.swaps), matched_pairs=count,
                baseline_peak_sum=baseline, simulated_peak_sum=after,
                full_plan_peak_sum=full_peak, reduction_pct=100 * (baseline - after) / baseline,
            ))

    summaries = []
    for scope, first_window in (("all_pairs", 1), ("exclude_first_fit", 2)):
        for method in ("gap_padded", "max_delta_padded"):
            selected = [r for r in rows if r["method"] == method and r["fit_window"] >= first_window]
            before = sum(r["baseline_peak_sum"] for r in selected)
            after = sum(r["simulated_peak_sum"] for r in selected)
            summaries.append(dict(
                scope=scope, method=method, pairs=len(selected),
                matched_pairs=sum(r["matched_pairs"] for r in selected),
                baseline_peak_sum=before, simulated_peak_sum=after,
                reduction_pct=100 * (before - after) / before,
                improved=sum(r["simulated_peak_sum"] < r["baseline_peak_sum"] for r in selected),
                unchanged=sum(r["simulated_peak_sum"] == r["baseline_peak_sum"] for r in selected),
                worse=sum(r["simulated_peak_sum"] > r["baseline_peak_sum"] for r in selected),
                min_reduction_pct=min(r["reduction_pct"] for r in selected),
                max_reduction_pct=max(r["reduction_pct"] for r in selected),
            ))
    return rows, summaries, digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path, help="Archived full-plan holdout windows.csv")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows, summaries, digest = evaluate(args.folder, args.reference)
    args.out.mkdir(parents=True, exist_ok=False)
    write_table(args.out / "windows.csv", rows)
    write_table(args.out / "summary.csv", summaries)
    print("window snapshots SHA-256", digest)
    for row in summaries:
        print(row)
