"""Export a single Qwen supplement and clearly label all historical controls."""
import argparse
import csv
from pathlib import Path
import statistics

if __package__:
    from . import engine, export, run
    from .qwen_extra import FIXED
else:
    import engine, export, run
    from qwen_extra import FIXED


def audit_ranks(log, row):
    lines = log.read_text(errors="replace").splitlines()
    expected = None
    for rank in range(8):
        local = [s for s in lines if f" EP{rank}]" in s]
        method = row["method"]
        if method in FIXED:
            size = int(method[5:])
            if (not any(s.endswith(f"[B300] variant={method}") for s in local)
                    or not any(f"[AERO] TRACK: window={size} " in s for s in local)):
                raise ValueError(f"Wrong or missing fixed interval on EP{rank}")
        issues = [(int(m[1]), int(m[2])) for s in local if (m := engine._ISSUE.search(s))]
        commits = [(int(m[1]), int(m[3])) for s in local if (m := engine._COMMIT.search(s))]
        if commits != [(n, sum(p[1] for p in issues[:i+1])) for i, (_, n) in enumerate(issues)]:
            raise ValueError("Incomplete commit sequence")
        if expected is not None and issues != expected:
            raise ValueError("Inconsistent cross-rank plans")
        expected = issues
        if not any("qwen audit passed" in s for s in local):
            raise ValueError("Missing Qwen audit")
        budget = 150 if row["method"] == "half" else 300
        if not any(f"budget={budget} min_swaps=8" in s for s in local):
            raise ValueError("Wrong search budget")
    if len(expected) != row["commits"] or sum(n for _, n in expected) != row["committed_pairs"]:
        raise ValueError("Incomplete audit")


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        w.writerows(rows)


def audit_static_layout(folder, log_path):
    proof = run.read(folder / "static.json")
    log = log_path.read_text(errors="replace")
    if any(log.count(f"static map verified rank={r} sha={proof['mapping']}") != 1 for r in range(8)):
        raise ValueError("Missing verified static layout")
    return proof


def report(folder, out):
    ref = folder.parent / "q235-prefill-01/runs"
    done, = (folder / "runs").glob("*/done.json")
    row, outputs, _ = export.read_run(done)
    if (row["requests"], row["input_len"], row["output_len"], row["concurrency"]) != (8192,1024,1,128):
        raise ValueError("Unexpected stream")
    if row["method"] in FIXED + ("half",):
        audit_ranks(done.parent / "server.log", row)
    if row["method"] in ("moetuner", "datafore"):
        proof = audit_static_layout(folder, done.parent / "server.log")
        row["mapping_sha256"] = proof["mapping"]
    pairs = []
    out.mkdir(parents=True, exist_ok=True)
    windows = export.window_rows(done.parent, row)
    if windows:
        write_csv(out / "windows.csv", export.WINDOW_FIELDS, windows)
        row["max_worst_ratio"] = max(w[-1] for w in windows if w[-1])
    for baseline in ("identity", "aero", "static", "eplb"):
        rates = []
        for b in (1,2,3):
            path = ref / f"prefill-{row['scenario']}-{b:02}-{baseline}/done.json"
            control, other, _ = export.read_run(path)
            if any(row[k] != control[k] for k in export.CONDITION if k != "code_sha"):
                raise ValueError("Historical input or configuration mismatch")
            matches = sum(x == y for x,y in zip(outputs, other))
            pairs.append((row["method"], baseline, b, control["code_sha"], control["requests_per_s"],
                          100*(row["requests_per_s"]/control["requests_per_s"]-1), matches))
            rates.append(control["requests_per_s"])
        row[baseline + "_median_req_s"] = statistics.median(rates)
        row[baseline + "_change_pct"] = 100*(row["requests_per_s"]/statistics.median(rates)-1)
    row["matches_identity"] = pairs[0][-1]
    write_csv(out / "summary.csv", row, [row.values()])
    write_csv(out / "pairs.csv", ("method","historical_control","historical_block","historical_code",
                                    "control_req_s","throughput_change_pct","matching_requests"),pairs)
    print({k: v for k,v in row.items() if k in ("requests_per_s","commits","committed_pairs","host_ms",
          "staging_skips","migration_outcome","max_worst_ratio","matches_identity","windows",
          "planned_pairs","searches","candidate_checks","sampled_forwards","alignment","QUIET")
          or k.endswith("_change_pct")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    report(args.folder,args.out)
