"""Audit and export a drained Prover-to-BookCorpus run. No raw requests leave the session."""
import argparse
import bisect
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import statistics

if __package__:
    from . import engine, export, run
    from .qwen_extra_report import audit_ranks
else:
    import engine, export, run
    from qwen_extra_report import audit_ranks


METHODS = ("identity", "aero", "static", "eplb")
SCENARIO = "prover_book"
SEGMENTS = (("all", 0, 4096), ("first256", 0, 256), ("remaining3840", 256, 4096))


def check(cond, why):
    if not cond:
        raise ValueError(why)


def timings(path, row):
    events = []
    with (path/"requests.jsonl").open() as src:
        for i, line in enumerate(src):
            r = json.loads(line)
            phase = i // 4096
            check(r["index"] == i and r["phase"] == phase and
                  r["domain"] == ("book" if phase else "prover") and
                  r["input_tokens"] == row["input_len"] and r["output_tokens"] == 1,
                  f"Invalid request or source at index {i}")
            start, end, ttft = (export.number(r[k]) for k in ("start_s", "end_s", "ttft_ms"))
            check(start < end <= row["duration_s"] + 1e-6 and ttft <= 1000*(end-start) + 1e-5,
                  f"Inconsistent request timing at index {i}")
            events.append((start, end, ttft, r["input_sha256"]))
    check(len(events) == 8192, "Expected 8192 requests")
    gap = min(r[0] for r in events[4096:]) - max(r[1] for r in events[:4096])
    check(gap >= 0, "First BookCorpus request preceded the last Prover completion")
    check(all(a[0] <= b[0] for a,b in zip(events, events[1:])), "Unexpected submission order")
    times = sorted(r[2] for r in events)
    check(math.isclose(row["mean_ttft_ms"], statistics.mean(times)) and
          math.isclose(row["p95_ttft_ms"], times[math.ceil(.95 * len(times))-1]),
          "Client TTFT summary disagrees with request times")
    row["drain_gap_ms"] = 1000*gap
    return events


def segments(row, events, outputs, reference, ref_outputs):
    for phase, domain in enumerate(("prover", "book")):
        for part, lo, hi in SEGMENTS:
            a, b = phase*4096 + lo, phase*4096 + hi
            section = events[a:b]
            ts = sorted(r[2] for r in section)
            first, last = min(r[0] for r in section), max(r[1] for r in section)
            matches = sum(outputs[i] == ref_outputs[i] for i in range(a,b))
            yield dict(method=row["method"], domain=domain, part=part, first_request=a+1,
                       last_request=b, requests=b-a, unique_inputs=len({r[3] for r in section}),
                       first_send_s=first, last_completion_s=last, span_s=last-first,
                       requests_per_s=(b-a)/(last-first), mean_ttft_ms=statistics.mean(ts),
                       p95_ttft_ms=ts[math.ceil(.95 * len(ts))-1], reference=reference,
                       matching_requests=matches, agreement_pct=100*matches/(b-a))


def timeline(path, events, row):
    """Use one-second EP0 timestamps only after checking the HTTP and client clocks."""
    meta = run.read(path/"summary.json")
    sent = [x[0] for x in events]
    start = (meta.get("start_unix_ns") or 0)/1e9
    end = (meta.get("end_unix_ns") or 0)/1e9
    aligned = bool(start and abs(end-start-row["duration_s"]) <= .02)
    http, plans, trace = [], [], []
    committed = 0
    with (path/"server.log").open(errors="replace") as f:
        for line in f:
            rank = engine._RANK.search(line)
            request = "POST /generate HTTP" in line
            if not request and (not rank or rank[1] != "0"):
                continue
            try:
                second = datetime.strptime(line[1:20], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                second = None
            if request:
                http.append(second)
                continue
            if m := engine._WINDOW.search(line):
                window, state, count, action = int(m[1]), m[3], int(m[6]), "evaluation"
            elif m := engine._ISSUE.search(line):
                window, state, count, action = int(m[1]), "", int(m[2]), "issue"
                plans.append(window)
            elif m := engine._COMMIT.search(line):
                check(committed < len(plans), "No preceding issue for a commit")
                window, state, count, action = plans[committed], "", int(m[1]), "commit"
                committed += 1
            else:
                continue
            trace.append((second, window, action, state, count))
    check(committed == row["commits"], "Incomplete EP0 timeline")
    aligned = (aligned and len(http) >= len(sent) and
               all(t is not None and abs(t-start-offset) <= 1.1
                   for t,offset in zip(http[-len(sent):],sent)))
    result = []
    for second, window, action, state, count in trace:
        valid = aligned and second is not None and second+1 >= start and second <= end
        result.append(dict(window=window, event=action, state=state, pairs=count,
                           sent_low=bisect.bisect_left(sent,second-start) if valid else None,
                           sent_high=bisect.bisect_left(sent,second+1-start) if valid else None))
    return result


def verify_service(path, row, *, concurrency=128, input_len=1024):
    check(type(concurrency) is int and 0 < concurrency <= 4096, "Invalid requested concurrency")
    method = row["method"]
    check(row["model_id"] == "q235" and row["suite"] == "prefill" and row["scenario"] == SCENARIO
          and (row["ep"],row["requests"],row["input_len"],row["output_len"],
               row["concurrency"],row["probes"],row["block"]) == (8,8192,input_len,1,concurrency,0,1),
          "Expected the EP8 Prover/BookCorpus 8192-request prefill stream")
    actual = engine.audit(path/"server.log", method)
    check(actual["active"] and all(row[k] == actual[k] for k in export.CHECKS + ("migration_outcome",)),
          f"Missing or inconsistent live evidence for {method}")
    if method == "aero":
        check(row["migration_outcome"] in ("committed","policy_noop") and not row["staging_skips"]
              and row["issued_pairs"] == row["committed_pairs"] and row["issued_plans"] == row["commits"]
              and not row["FIXED"] and row["alignment"] == 128, "Invalid AERO migration evidence")
        audit_ranks(path/"server.log", row)
    if method == "eplb":
        check(row["eplb_updates"] > 0, "No live EPLB update")


def save(path, fields, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def report(folder, out, *, concurrency=128, input_len=1024):
    if out.exists():
        raise FileExistsError("Choose a new report directory")
    group, samples, windows, trace = {}, {}, [], []
    for method in METHODS:
        trial = run.Trial("prefill", 8, 8192, input_len, 1, concurrency, 1, SCENARIO, method)
        path = folder/"runs"/trial.key
        if not (path/"done.json").is_file():
            continue
        record = export.read_run(path/"done.json")
        row = record[0]
        check(row["method"] == method, "Method and directory disagree")
        verify_service(path, row, concurrency=concurrency, input_len=input_len)
        samples[method] = timings(path, row)
        if method == "aero":
            trace = timeline(path, samples[method], row)
        group[method] = record
        windows.extend(dict(zip(export.WINDOW_FIELDS,w)) for w in export.window_rows(path,row))
    check(len(group) >= 2, "Need at least two completed, distinct methods")
    ref = next(iter(group))
    rows = [v[0] for v in group.values()]
    for row in rows:
        check(all(row[k] == rows[0][k] for k in export.GROUP) and
              all(r[3] == x[3] for r,x in zip(samples[row["method"]], samples[ref])),
              "Workload, per-request input, deployment or revision mismatch")
    pairs = list(export.group_comparisons(group))
    seg = [r for method,(row,outputs,_) in group.items()
           for r in segments(row, samples[method], outputs, ref, group[ref][1])]
    controls = {(r["domain"],r["part"]):r for r in seg if r["method"] == ref}
    for r in seg:
        control = controls[r["domain"],r["part"]]
        r["throughput_gain_pct"] = 100*(r["requests_per_s"]/control["requests_per_s"] - 1)
        for metric in ("mean_ttft_ms", "p95_ttft_ms"):
            r[metric[:-3]+"_reduction_pct"] = 100*(1-r[metric]/control[metric]) if control[metric] else None
    agreement = all(p["matching_requests"] == 8192 for p in pairs)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"summary.csv", export.SUMMARY + ("drain_gap_ms",), rows)
    save(out/"pairs.csv", export.PAIRS, pairs)
    save(out/"windows.csv", export.WINDOW_FIELDS, windows)
    save(out/"segments.csv", list(seg[0]), seg)
    if trace:
        save(out/"events.csv", list(trace[0]), trace)
    notes = [
        "# Qwen3-235B-A22B-FP8 · Prover to BookCorpus",
        "",
        f"Completed methods ({len(group)}/4) — {', '.join(group)}. One run per method.",
        f"Matched model revision `{rows[0]['model_revision']}`, code `{rows[0]['code_sha']}`.",
        f"Matched ordered input SHA-256 `{rows[0]['workload_sha256']}`.",
        f"All outputs match across methods — {agreement}. Exact one-token agreement is not task accuracy.",
        f"EP8, concurrency {concurrency}, {input_len} input tokens and one generated token per request.",
        "The client drained requests 1–4096 (Prover) before sending 4097–8192 (BookCorpus).",
        "Full throughput uses the original client duration, including the inter-domain gap.",
        "Segment rates divide cohort size by the span from its first send to its last completion.",
        "The first 256 and remaining 3840 requests can overlap within a domain. Their spans are not additive.",
        "TTFT P95 uses nearest rank. The first 256 BookCorpus requests describe the transition.",
        "AERO events use EP0 log order. Sent counts bound the cumulative requests during the logged second.",
        "Blank sent bounds indicate unavailable or unverified alignment. Commit window IDs refer to the issuing plan.",
        "Window load ratios precede planning. Cumulative host time does not measure blocking time.",
        "",
    ]
    for row in rows:
        notes.append(f"- {row['method']} — {row['requests_per_s']:.3f} requests/s, "
                     f"drain gap {row['drain_gap_ms']:.3f} ms, {row['commits']} AERO commits, "
                     f"{row['committed_pairs']} committed pairs, {row['eplb_updates']} EPLB updates.")
    if not agreement:
        notes.append("\n**Output mismatch. Investigate before interpreting throughput.**")
    (out/"provenance.md").write_text("\n".join(notes)+"\n")
    check(agreement, "Output mismatch. Diagnostics saved in new report directory")
    return len(group), len(pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--concurrency", type=int, default=128)
    p.add_argument("--input-len", type=int, default=1024)
    args = p.parse_args()
    print("Completed methods, paired comparisons", report(args.folder, args.out, concurrency=args.concurrency, input_len=args.input_len))
