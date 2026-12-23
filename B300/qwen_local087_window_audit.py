"""Audit the existing LOCAL-083/084 32-output scheduler controls on CPU."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import re
from pathlib import Path

import engine
import export
from qwen_local083_modes import save


THRESHOLD = 0.05 / 8


def read_arm(private, label):
    done, = (private / label / "runs").glob("*/done.json")
    record = export.read_run(done)
    row = record[0]
    path = done.parent
    audit = engine.audit(path / "server.log", "aero")
    if not audit["active"] or any(row[key] != audit[key] for key in export.CHECKS):
        raise ValueError(f"Backend audit differs for {label}")
    windows = [dict(zip(export.WINDOW_FIELDS, fields))
               for fields in export.window_rows(path, row)]
    return path, record, windows


def window_summary(domain, mode, row, windows):
    counts = Counter()
    transitions = {}
    previous = "FIXED" if mode == "fixed16" else "TRACK"
    for window in windows:
        state = window["next_state"]
        transition = transitions.setdefault((previous, state), Counter())
        transition["windows"] += 1
        previous = state
        if not window["samples"]:
            if window["steps"]:
                raise ValueError("An empty window searched")
            counts["empty"] += 1
            transition["empty"] += 1
            continue
        counts["nonempty"] += 1
        transition["nonempty"] += 1
        small = window["headroom"] < THRESHOLD
        if small:
            counts["small_headroom"] += 1
        if window["steps"]:
            counts["searched"] += 1
            transition["searched"] += 1
            counts["searched_small_headroom"] += int(small)
        elif small:
            counts["small_headroom_no_search"] += 1
            transition["small_headroom_no_search"] += 1
        else:
            counts["other_nonempty_no_search"] += 1
            transition["other_nonempty_no_search"] += 1
    if counts["searched"] != row["searches"]:
        raise ValueError("Search count differs from actual audit")
    if sum(w["samples"] for w in windows) != row["sampled_forwards"]:
        raise ValueError("Sample count differs from actual audit")
    states = Counter(w["next_state"] for w in windows)
    summary = dict(domain=domain, mode=mode, requests=row["requests"],
                   sampled_forwards=row["sampled_forwards"], windows=len(windows),
                   empty=counts["empty"], nonempty=counts["nonempty"],
                   small_headroom=counts["small_headroom"],
                   small_headroom_no_search=counts["small_headroom_no_search"],
                   other_nonempty_no_search=counts["other_nonempty_no_search"],
                   searches=counts["searched"],
                   searched_small_headroom=counts["searched_small_headroom"],
                   TRACK=states["TRACK"], RECOVER=states["RECOVER"],
                   QUIET=states["QUIET"], FIXED=states["FIXED"],
                   commits=row["commits"], committed_pairs=row["committed_pairs"])
    return summary, [dict(domain=domain, mode=mode, previous_state=old,
                          next_state=new, windows=counts["windows"],
                          empty=counts["empty"], nonempty=counts["nonempty"],
                          searches=counts["searched"],
                          small_headroom_no_search=counts["small_headroom_no_search"],
                          other_nonempty_no_search=counts["other_nonempty_no_search"])
                     for (old, new), counts in sorted(transitions.items())]


def boundary_times(path, row, mode):
    meta = json.loads((path / "summary.json").read_text())
    origin = meta["start_unix_ns"] / 1e9
    end = meta["end_unix_ns"] / 1e9
    requests = list(map(json.loads, (path / "requests.jsonl").open()))
    if len(requests) != 8192 or any(
        r["index"] != i or r["phase"] != i // 4096 or
        r["domain"] != ("book" if i >= 4096 else "prover") or
        r["output_tokens"] != 32 for i, r in enumerate(requests)
    ):
        raise ValueError("Actual ordered dual workload differs")
    boundary = min(r["start_s"] for r in requests[4096:])
    gap = boundary - max(r["end_s"] for r in requests[:4096])
    if gap < 0 or abs(end - origin - row["duration_s"]) > .02:
        raise ValueError("Drained boundary or client wall clock unavailable")
    http, issues, events = [], [], []
    committed = 0
    with (path / "server.log").open(errors="replace") as file:
        for line in file:
            request = "POST /generate HTTP" in line
            rank = engine._RANK.search(line)
            if not request and (not rank or rank[1] != "0"):
                continue
            second = datetime.strptime(line[1:20], "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc).timestamp()
            if request:
                http.append(second)
            elif (match := engine._WINDOW.search(line)) and int(match[4]):
                events.append(("search_complete", int(match[1]), second))
            elif match := engine._ISSUE.search(line):
                issues.append(int(match[1]))
            elif engine._COMMIT.search(line):
                events.append(("commit", issues[committed], second))
                committed += 1
    aligned = len(http) >= len(requests) and all(
        abs(second - origin - request["start_s"]) <= 1.1
        for second, request in zip(http[-len(requests):], requests)
    )
    if committed != row["commits"] or sum(e[0] == "search_complete" for e in events) != row["searches"]:
        raise ValueError("Incomplete search/commit event sequence")
    results = []
    for action in ("search_complete", "commit"):
        selected = [(window, second - origin - boundary, second + 1 - origin - boundary)
                    for kind, window, second in events if kind == action]
        overlap = [w for w, lo, hi in selected if lo < 0 <= hi]
        after = [(w, lo, hi) for w, lo, hi in selected if lo >= 0]
        first = after[0] if after and aligned else (None, None, None)
        results.append(dict(mode=mode, event=action, clock_verified=aligned,
                            drain_gap_ms=gap * 1000, overlap_windows=";".join(map(str, overlap)) if aligned else "",
                            first_definitely_after_window=first[0],
                            lower_s=first[1], upper_s=first[2]))
    return results


def kv_tokens(path):
    values = {}
    for line in (path / "server.log").open(errors="replace"):
        rank = engine._RANK.search(line)
        match = re.search(r"KV Cache is allocated\. #tokens: (\d+)", line)
        if rank and match:
            if rank[1] in values:
                raise ValueError("Duplicate rank capacity")
            values[rank[1]] = int(match[1])
    if set(values) != set(map(str, range(8))) or len(set(values.values())) != 1:
        raise ValueError("Incomplete actual rank capacity")
    return next(iter(values.values()))


def report(private, out):
    summaries, transitions, outputs, boundary = [], [], [], []
    for domain in ("prover", "book", "prover_book"):
        prefix = f"q235-local084-{domain}"
        fixed_label = f"q235-local083-{domain}-fixed16-01" if domain != "prover_book" else f"{prefix}-fixed16-32"
        fixed_path, fixed, fixed_windows = read_arm(private, fixed_label)
        aero_path, aero, aero_windows = read_arm(private, f"{prefix}-aero-32")
        manifests = [json.loads((path.parent.parent / "manifest.json").read_text())
                     for path in (fixed_path, aero_path)]
        for key in ("runtime_code_sha", "strict_source_sha256", "config"):
            if manifests[0][key] != manifests[1][key]:
                raise ValueError(f"Runtime manifest differs for {domain}: {key}")
        capacity, aero_capacity = kv_tokens(fixed_path), kv_tokens(aero_path)
        if capacity != aero_capacity:
            raise ValueError(f"Realized KV differs for {domain}")
        pair = export.compare((dict(aero[0], code_sha=fixed[0]["code_sha"]), aero[1], aero[2]), fixed)
        outputs.append(dict(domain=domain, requests=aero[0]["requests"],
                            matching_fixed16=pair["matching_requests"],
                            agreement_pct=pair["agreement_pct"], kv_tokens=capacity))
        for mode, record, windows in (("fixed16", fixed, fixed_windows), ("aero", aero, aero_windows)):
            summary, state_rows = window_summary(domain, mode, record[0], windows)
            summaries.append(summary)
            transitions.extend(state_rows)
        if domain == "prover_book":
            boundary.extend(boundary_times(fixed_path, fixed[0], "fixed16"))
            boundary.extend(boundary_times(aero_path, aero[0], "aero"))
    out.mkdir(parents=True, exist_ok=False)
    save(out / "windows.csv", summaries)
    save(out / "state-transitions.csv", transitions)
    save(out / "output-agreement.csv", outputs)
    save(out / "boundary.csv", boundary)
    (out / "provenance.md").write_text(
        "CPU audit of existing completed EP8 C128 1024/32 arms. Re-read actual done markers, "
        "ordered requests, server logs and window counts. Small headroom is 0.05/8. State is "
        "the controller decision after a window; an empty adaptive window resets TRACK. "
        "Nonempty low-headroom skips are separated from other skips and from empty windows. "
        "Search timing is the logged completed evaluation, not planner start; commit timing "
        "is the logged completion, linked to the actual issued window. Boundary bounds use the "
        "client's first Book send and one-second EP0 log timestamps, checked against the "
        "client wall clock and the ordered HTTP send timestamps. Overlap windows cannot be "
        "assigned definitively to either side. No new GPU work; raw inputs and output digests stay private.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.private, args.out)
