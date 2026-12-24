"""CPU-only: after the domain switch, how long did the observed service deficit last?

With no --private, report only the two observed completion milestones. With
--private, validate archived requests and emit aggregate 128-completion points.
Positive gap = AERO reaches that completion count earlier. No causal attribution.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from workload import digest

BASE = Path(__file__).resolve().parent / "results"
ARMS = ("aero", "oneshot", "identity", "static", "moetuner", "datafore", "eplballtoall")
STREAM = "ef6e8f147145cf3066f13f9be4099e901eed0210a5775ab4d9001ad0537bf101"


def check(value, what):
    if not value:
        raise ValueError(what)


def moments(arm, private=None):
    name = f"v3-local079-dual-{arm}-01"
    base = BASE / name
    public = json.loads((base / "summary.json").read_text())
    meta = json.loads((base / "manifest.json").read_text())["workload"]
    check(public["actual_complete"] and public["actual_backend_verified"] and
          public["actual_pool_values"] == [1767296]*8 and public["arm"] == arm and
          (meta["workload_sha256"], meta["concurrency"], meta["count"], meta["input_len"],
           meta["output_len"]) == (STREAM,128,8192,1024,1), f"unmatched {arm}")
    with (base/"phase-metrics.csv").open() as f:
        book, = [r for r in csv.DictReader(f) if r["domain"] == "book"]
    total = float(book["end_s"]) - float(book["start_s"])
    first = 512 / float(book["first_512_req_s"])
    check(int(book["completed"]) == 4096 and
          math.isclose(total, first + 3584 / float(book["remaining_req_s"])), "phase mismatch")
    observed = {512: first, 4096: total}
    if private is None:
        return observed
    folder = private / name
    s = json.loads((folder/"summary.json").read_text())
    with (folder/"requests.jsonl").open() as fp:
        data = [json.loads(line) for line in fp]
    check(s["valid"] and len(data) == s["completed"] == 8192 and
          math.isclose(public["duration_s"], s["duration_s"], abs_tol=1e-6) and
          digest([r["output_sha256"] for r in data]) == s["outputs_sha256"], "request ledger")
    check(s["workload_sha256"] == STREAM == digest([
        [r["index"],r["phase"],r["domain"],r["input_sha256"],r["output_tokens"]] for r in data
    ]), "ordered inputs")
    for i,r in enumerate(data):
        check("error" not in r and r["index"] == i and r["input_tokens"] == 1024 and
              0 <= r["start_s"] <= r["end_s"] <= s["duration_s"], "invalid request")
    start = min(r["start_s"] for r in data[4096:])
    check(max(r["end_s"] for r in data[:4096]) <= start, "undrained boundary")
    times = sorted(r["end_s"]-start for r in data[4096:])
    check(all(math.isclose(times[k-1],t,abs_tol=1e-6) for k,t in observed.items()), "public/private mismatch")
    return {k:times[k-1] for k in range(128,4097,128)}


def contrast(a, b, arm):
    check(set(a) == set(b) and 512 in a and 4096 in a, "unpaired milestones")
    for k in sorted(a):
        check(math.isfinite(a[k]) and math.isfinite(b[k]) and min(a[k],b[k])>0, "clock")
        yield dict(baseline=arm, book_completions=k, aero_seconds=a[k], baseline_seconds=b[k],
                   saving_s=b[k]-a[k], cumulative_throughput_gain_pct=100*(b[k]/a[k]-1),
                   saving_after_first_512_s=((b[k]-b[512])-(a[k]-a[512])) if k>512 else "")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private",type=Path,help="Private parent of LOCAL-079 V3 arm directories")
    p.add_argument("--out",type=Path,help="New aggregate CSV, default stdout")
    p.add_argument("--baselines",choices=ARMS[1:],nargs="+",default=ARMS[1:])
    args=p.parse_args()
    a=moments("aero",args.private)
    rows=[r for arm in args.baselines for r in contrast(a,moments(arm,args.private),arm)]
    fp=args.out.open("x",newline="") if args.out else sys.stdout
    try:
        writer=csv.DictWriter(fp,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.out:
            fp.close()


if __name__ == "__main__":
    main()
