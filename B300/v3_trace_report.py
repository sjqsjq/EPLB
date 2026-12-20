"""Reduce private V3 digests to layer indexes and equality counts only."""
import json
import re
from pathlib import Path
import sys

LAYERS = range(3, 61)
ARMS = ("original", "repeat", "online", "direct")


def load_layers(folder, arm):
    combined = {i: {"experts": {}} for i in LAYERS}
    for rank in range(8):
        source = folder / f"{arm}-512.{rank}.jsonl"
        rows = [json.loads(s) for s in source.read_text().splitlines()]
        if [r["layer"] for r in rows] != list(LAYERS):
            raise ValueError("missing or duplicate MoE layers")
        for row in rows:
            if row["rank"] != rank or row["shape"] != [1024 if rank == 0 else 0, 7168]:
                raise ValueError(f"unexpected DP shape or rank {rank} {row['shape']}")
            if row["combined_shape"] != row["shape"]:
                raise ValueError("mismatched combine shape")
            agg = combined[row["layer"]]
            if agg["experts"].keys() & row["experts"].keys():
                raise ValueError("duplicate logical expert across ranks")
            agg["experts"].update(row["experts"])
            for key in ("inputs", "routes", "weights", "partial_shape", "partial", "combined"):
                agg.setdefault(key, []).append(row[key])
    if any(sum(v[0] for v in agg["experts"].values()) != 1024*8 for agg in combined.values()):
        raise ValueError("incomplete expert output coverage")
    return combined


def compare(a, b):
    result = {}
    for key in a[3]:
        diff = [i for i in LAYERS if a[i][key] != b[i][key]]
        result[key] = dict(first=diff[0] if diff else None, count=len(diff))
    return result


def report(folder):
    audit = json.loads((folder / "audit.json").read_text())
    outcome = audit.get("migration_outcome")
    if (outcome not in ("committed", "committed_with_skips") or not audit["searches"]
            or not audit["commits"] or bool(audit["staging_skips"]) != (outcome == "committed_with_skips")):
        raise ValueError("no verified migration")
    log = (folder / "online-server.log").read_text(errors="replace")
    tensors = 0
    expected = None
    for r in range(8):
        lines = [line for line in log.splitlines() if f" EP{r}]" in line]
        issued = [int(m[1]) for line in lines if (m := re.search(r"issued (\d+) swap", line))]
        commits = [tuple(map(int, m.groups())) for line in lines
                   if (m := re.search(r"(\d+) swap\(s\) done .*?total=(\d+)", line))]
        sizes = [int(m[1]) for line in lines
                 if (m := re.search(rf"IPC byte audit passed: rank={r} tensors=(\d+)", line))]
        if (len(commits) != audit["commits"] or sum(issued) != audit["committed_pairs"]
                or len(sizes) != len(commits) or len(issued) != len(commits)
                or sum("published mapping audit passed" in line for line in lines) != len(commits)
                or any((n, sum(issued[:i+1])) != commits[i] for i, n in enumerate(issued))
                or (expected is not None and commits != expected)):
            raise ValueError(f"rank {r} migration audit failed")
        tensors += sum(sizes)
        expected = commits
    layers = {arm: load_layers(folder, arm) for arm in ARMS}
    probes = {arm: json.loads((folder / f"{arm}-probe.json").read_text()) for arm in ARMS}
    for rows in probes.values():
        if [r["index"] for r in rows] != [0, 512, 1024, 1536]:
            raise ValueError("missing probes")
    result = dict(scope="diagnostic_only", migration_outcome=outcome,
                  staging_skips=audit["staging_skips"], commits=audit["commits"],
                  pairs=audit["committed_pairs"], verified_tensors=tensors)
    for a, b in (("original", "repeat"), ("original", "online"), ("original", "direct"),
                 ("online", "direct")):
        result[f"{a}_{b}"] = dict(compare(layers[a], layers[b]),
                                    token_equal=[x["token"] == y["token"]
                                                 for x, y in zip(probes[a], probes[b])])
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
