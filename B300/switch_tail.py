"""Aggregate existing q235 switch logs. Does not start a server or read prompts."""
import argparse
import bisect
from datetime import datetime, timezone
import json
import math
from pathlib import Path

METHODS = ("identity", "aero", "eplb", "static")


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def read_arm(folder):
    meta = json.loads((folder/"summary.json").read_text())
    if not (folder/"done.json").is_file() or not meta["valid"] or (
            meta["scenario"], meta["count"], meta["input_len"], meta["output_len"],
            meta["completed"], meta["concurrency"]) != ("switch", 8192, 1024, 1, 8192, 128):
        raise ValueError(f"incomplete or unexpected workload in {folder.name}")
    rows = [json.loads(s) for s in (folder/"requests.jsonl").read_text().splitlines()]
    rows.sort(key=lambda r: r["start_s"])
    if len(rows) != 8192:
        raise ValueError("incomplete log")
    for i, row in enumerate(rows):
        if (row["index"] != i or row["phase"] != i//2048 or row["output_tokens"] != 1
                or row["domain"] != ("prover", "book")[i//2048 % 2]
                or not math.isfinite(row["ttft_ms"]) or row["ttft_ms"] <= 0):
            raise ValueError("unexpected request sequence or measurement")
    if p95([r["ttft_ms"] for r in rows]) != meta["p95_ttft_ms"]:
        raise ValueError("whole-run P95 does not reproduce")
    return meta, rows


def locations(folder, meta, rows):
    start, end = (meta[k]/1e9 for k in ("start_unix_ns", "end_unix_ns"))
    if abs(end - start - meta["duration_s"]) > .02:
        raise ValueError("clock drift")
    stamps = [r["start_s"] for r in rows]
    positions = []
    seen = []
    for line in (folder/"server.log").open(errors="replace"):
        if "POST /generate HTTP" not in line and not (" EP0]" in line and "swap(s) done" in line):
            continue
        ts = datetime.strptime(line[1:20], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        if "POST /generate HTTP" in line:
            seen.append(ts)
        else:
            if ts+1 < start or ts > end:
                raise ValueError("commit outside timed workload")
            positions.append((bisect.bisect_left(stamps, ts-start),
                              bisect.bisect_left(stamps, ts+1-start)))
    # Streaming HTTP response headers are logged before token generation.
    if (len(seen) < len(rows) or any(abs(t - start - sent) > 1.1
                                    for t, sent in zip(seen[-len(rows):], stamps))
            or len(positions) != json.loads((folder/"audit.json").read_text())["commits"]):
        raise ValueError("unverified alignment or incomplete commit log")
    return positions


def summarize(runs, block):
    base = f"prefill-switch-{block:02}-"
    trials = {m: read_arm(runs/(base+m)) for m in METHODS}
    meta, ref = trials["identity"]
    for other, rows in trials.values():
        if (meta["workload_sha256"] != other["workload_sha256"]
                or any(x["input_sha256"] != y["input_sha256"] for x, y in zip(ref, rows))):
            raise ValueError("input mismatch")
    lines = [f"## Block {block}", "", "| 段 | 发送位置 | 每方法样本数 | Identity | AERO | 动态 EPLB | 静态 EPLB |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for phase, domain in enumerate(("Prover", "Book", "Prover", "Book")):
        start = 2048*phase
        threshold = p95([r["ttft_ms"] for r in ref[start:start+2048]])
        for offset, n in ((0, 256), (256, 1792)):
            sl = slice(start+offset, start+offset+n)
            h = p95([r["ttft_ms"] for r in ref[sl]])
            cells = []
            for method in METHODS:
                t = [r["ttft_ms"] for r in trials[method][1][sl]]
                cells.append(f"{p95(t):.1f} / {100*sum(x>threshold for x in t)/n:.1f}% / "
                             f"{100*sum(x>h for x in t)/n:.1f}%")
            lines.append(f"| {phase+1} {domain} | {offset+1}–{offset+n} | {n} | " +
                         " | ".join(cells) + " |")
    loc = locations(runs/(base+"aero"), *trials["aero"])
    lines += ["", "AERO 每次提交所在秒内，累计已发送的请求数范围为 " +
              ("、".join(f"{lo}–{hi}" for lo, hi in loc) if loc else "无提交") + "。", ""]
    lines += ["各方法使用自身全流 P95（未取整）比较。每格为严格超过阈值的条数 / 等于阈值的条数。",
              "", "| 方法 | 全流 P95 ms | 首段前 | 首段后 | 第 2 段前 | 第 2 段后 | 第 3 段前 | 第 3 段后 | 第 4 段前 | 第 4 段后 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        times = [row["ttft_ms"] for row in trials[method][1]]
        cutoff = p95(times)
        cells = []
        for phase in range(4):
            start = 2048 * phase
            for part in (times[start:start+256], times[start+256:start+2048]):
                cells.append(f"{sum(t > cutoff for t in part)} / {sum(t == cutoff for t in part)}")
        lines.append(f"| {method} | {cutoff:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--block", type=int, required=True)
    args = parser.parse_args()
    print(summarize(args.run_dir/"runs", args.block))
