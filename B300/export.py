"""Export only allowlisted aggregate fields from completed B300 runs."""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

if __package__:
    from .workload import digest, scenario_order
else:
    from workload import digest, scenario_order

SUITES = {"pilot", "main", "scale", "policy", "long", "prefill", "concurrency"}
METHODS = {"identity", "repeat", "aero", "static", "eplb", "fixed16", "fixed32",
           "fixed64", "all16", "immediate16"}
GROUP = ("suite", "scenario", "block", "ep", "code_sha", "staging_mib", "workload_sha256",
         "requests", "concurrency", "input_len", "output_len", "probes")
SPEED = ("duration_s", "requests_per_s", "output_tokens_per_s")
LATENCY = ("mean_ttft_ms", "p95_ttft_ms", "mean_tpot_ms", "p95_tpot_ms")
CHECKS = ("windows", "alignment", "sampled_forwards", "searches", "candidate_checks",
          "planned_pairs", "issued_plans", "issued_pairs", "commits", "committed_pairs",
          "host_ms", "staging_skips", "max_skipped_required_mib", "eplb_updates")
SUMMARY = GROUP + ("method", "elapsed_s", "unique_inputs", "merged_first_chunks",
                   "probes_match") + SPEED + LATENCY + CHECKS + (
                       "TRACK", "QUIET", "RECOVER", "FIXED", "warning_count")
PAIRS = GROUP + ("method", "baseline", "throughput_gain_pct", "service_time_reduction_pct",
                 "mean_ttft_reduction_pct", "p95_ttft_reduction_pct",
                 "mean_tpot_reduction_pct", "p95_tpot_reduction_pct",
                 "matching_requests", "agreement_pct", "probe_mismatches")


def require(condition):
    if not condition:
        raise ValueError("invalid or inconsistent B300 run, check local inputs")


def number(x, optional=False):
    if x is None and optional:
        return None
    require(type(x) in (int, float) and math.isfinite(x) and x >= 0)
    return x


def sha(value, length=64):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{%d}" % length, value))
    return value


def read_run(done):
    folder = done.parent
    run = json.loads(done.read_text())
    s = json.loads((folder / "summary.json").read_text())
    audit = run["audit"]
    require(s["valid"] is True and audit["active"] is True)
    require(run["suite"] in SUITES and run["method"] in METHODS and
            run["scenario"] == s["scenario"] and s["scenario"] in ("prover", "book", "switch"))
    row = dict(suite=run["suite"], scenario=s["scenario"], method=run["method"],
               code_sha=sha(run["code_sha"], 40), workload_sha256=sha(s["workload_sha256"]),
               elapsed_s=number(run["elapsed_s"]))
    for obj, keys in [(run, ("block", "ep", "staging_mib")),
                      (s, ("requests", "concurrency", "input_len", "output_len",
                           "unique_inputs", "merged_first_chunks", "probes"))]:
        for k in keys:
            require(type(obj[k]) is int and obj[k] >= (0 if k in ("probes", "merged_first_chunks") else 1))
            row[k] = obj[k]
    n = row["requests"]
    for key in ("count", "input_len", "output_len", "concurrency"):
        if key in run:
            require(run[key] == s[key])
    require(row["ep"] in (4, 8) and n == s["completed"] and not s["errors"]
            and not s["unsubmitted"] and row["probes"] <= n)
    row["probes_match"] = None
    if row["probes"]:
        require(s["probes_match"] is True)
        row["probes_match"] = True
    for k in SPEED + LATENCY:
        row[k] = number(s[k], optional=k in LATENCY)
    require(row["duration_s"] > 0 and
            math.isclose(row["requests_per_s"] * row["duration_s"], n, rel_tol=1e-6) and
            math.isclose(row["output_tokens_per_s"] * row["duration_s"],
                         n * row["output_len"], rel_tol=1e-6))
    for key in CHECKS:
        row[key] = number(audit.get(key), optional=True)
    for state in ("TRACK", "QUIET", "RECOVER", "FIXED"):
        row[state] = number(audit.get("states", {}).get(state, 0))
    row["warning_count"] = len(audit.get("warnings", []))

    def records(name, indices):
        inputs, outputs = [], []
        with (folder / (name + ".jsonl")).open() as source:
            for i, line in zip(indices, source):
                item = json.loads(line)
                require(item["index"] == i and item["output_tokens"] == row["output_len"]
                        and "error" not in item)
                inputs.append(sha(item["input_sha256"]))
                outputs.append(sha(item["output_sha256"]))
            require(not source.readline() and len(inputs) == len(indices))
        return inputs, outputs

    inputs, outputs = records("requests", range(n))
    keys = [[i, phase, domain, inputs[i], row["output_len"]]
            for i, (phase, domain) in enumerate(scenario_order(s["scenario"], n))]
    require(digest(keys) == row["workload_sha256"] and digest(outputs) == s["outputs_sha256"]
            and len(set(inputs)) == row["unique_inputs"])
    probes = []
    if row["probes"]:
        indices = [i*n//row["probes"] for i in range(row["probes"])]
        before, probes = records("probes_before", indices)
        after, repeated = records("probes_after", indices)
        require(before == after == [inputs[i] for i in indices] and probes == repeated)
    return row, outputs, probes


def compare(a, b):
    x, outputs, probes = a
    y, ref, control = b
    pair = {k: x[k] for k in GROUP}
    require(pair == {k: y[k] for k in GROUP})
    matches = sum(i == j for i, j in zip(outputs, ref))
    pair.update(method=x["method"], baseline=y["method"],
                throughput_gain_pct=100*(x["requests_per_s"]/y["requests_per_s"]-1),
                service_time_reduction_pct=100*(1-x["duration_s"]/y["duration_s"]),
                matching_requests=matches, agreement_pct=100*matches/len(ref),
                probe_mismatches=sum(i != j for i, j in zip(probes, control)) if control else None)
    for metric in LATENCY:
        pair[metric[:-3] + "_reduction_pct"] = (100*(1-x[metric]/y[metric])
                                               if y[metric] and x[metric] is not None else None)
    return pair


WINDOW = re.compile(
    r"\[AERO\] window=(\d+) samples=(\d+) state=(TRACK|QUIET|RECOVER|FIXED) "
    r"change=(None|[0-9.eE+-]+) headroom=([0-9.eE+-]+) steps=(\d+) checks=(\d+) "
    r"swaps=(\d+) worst_ratio=([0-9.eE+-]+)")
WINDOW_FIELDS = ("suite", "scenario", "block", "ep", "method", "window", "samples",
                 "next_state", "demand_change", "headroom", "steps", "checks", "planned_pairs",
                 "worst_padded_ratio")


def window_rows(folder, row):
    # Only the lead worker logs window decisions. Do not export timestamps,
    # arbitrary log lines, request bodies, hostnames or model paths.
    if not row.get("windows"):
        return []
    observed = {}
    with (folder / "server.log").open(errors="replace") as file:
        for line in file:
            m = WINDOW.search(line)
            if not m:
                continue
            idx, samples, state, change, headroom, steps, checks, swaps, ratio = m.groups()
            key = int(idx)
            observed[key] = [row[k] for k in WINDOW_FIELDS[:5]] + [
                key, int(samples), state, None if change == "None" else number(float(change)),
                number(float(headroom)), int(steps), int(checks), int(swaps),
                number(float(ratio)) if int(samples) else None]
    require(len(observed) == row["windows"])
    return [observed[k] for k in sorted(observed)]


def export(run_dir, out):
    groups = defaultdict(dict)
    windows = []
    for path in sorted((Path(run_dir) / "runs").glob("*/done.json")):
        item = read_run(path)
        row = item[0]
        windows.extend(window_rows(path.parent, row))
        group = groups[tuple(row[k] for k in GROUP)]
        if row["method"] in group:
            raise ValueError("duplicate completed method in one block, check local run folders")
        group[row["method"]] = item
    if not groups:
        raise ValueError("no completed B300 runs")
    rows, pairs = [], []
    for key in sorted(groups):
        g = groups[key]
        rows.extend(g[m][0] for m in sorted(g))
        if "identity" in g:
            for m in sorted(g.keys() - {"identity"}):
                pairs.append(compare(g[m], g["identity"]))
        if "aero" in g:
            for base in sorted(g.keys() - {"identity", "repeat", "aero"}):
                pairs.append(compare(g["aero"], g[base]))
        for control in ("all16", "immediate16"):
            if control in g and "fixed16" in g:
                pairs.append(compare(g["fixed16"], g[control]))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(WINDOW_FIELDS)
        writer.writerows(windows)
    for name, fields, data in (("summary", SUMMARY, rows), ("pairs", PAIRS, pairs)):
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)

    missing = sum("identity" not in group for group in groups.values())
    bad = sum(bool(p["probe_mismatches"]) for p in pairs)
    notes = ["# B300 实验核对", "",
             f"包含 {len(rows)} 次完整运行、{len(groups)} 个条件匹配的实验块和 {len(pairs)} 组比较。",
             f"其中 {missing} 个块缺少 Identity，{bad} 组比较存在跨运行串行探针差异。",
             f"有 {sum(r['warning_count'] > 0 for r in rows)} 次运行带有审计提醒，请核查本地日志。",
             "", "吞吐提升按方法吞吐量除以基准吞吐量后减一计算。延迟降幅以基准为分母。"
             "空白表示未测量或不可计算。并发输出一致率按请求序号与输出 token 哈希计算。"
             "repeat 对 Identity 的一致率用于判断相同基线重复运行时的波动。"
             "服务指标只计正式请求流，服务端审计覆盖整次启动，可能包含预热与探针。"
             "失败或尚未完成的运行未计入，单个实验块不能证明可重复性。", ""]
    if bad:
        notes += ["**存在串行输出差异，请先核查原因，再引用相关性能数字。**", ""]
    notes += ["| 实验 | 负载 | EP | 输入/输出 | 并发 | 组号 | 方法 / 基准 | 吞吐提升 | 并发输出一致率 | 探针差异数 |",
              "|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for p in pairs:
        mismatch = p["probe_mismatches"] if p["probes"] else "未测"
        notes.append(f"| {p['suite']} | {p['scenario']} | {p['ep']} | {p['input_len']}/{p['output_len']} "
                     f"| {p['concurrency']} | {p['block']} | {p['method']} / {p['baseline']} "
                     f"| {p['throughput_gain_pct']:+.2f}% | {p['agreement_pct']:.2f}% | {mismatch} |")
    (out / "review.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    return len(rows), len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runs, pairs = export(args.run_dir, args.out)
    print(f"{runs} completed runs, {pairs} matched comparisons")
