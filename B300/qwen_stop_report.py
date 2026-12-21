"""Reduce the stop-threshold exploratory trial against archived multi-token controls."""
import argparse
import re
from pathlib import Path

if __package__:
    from . import export, run
    from .qwen_extra_report import audit_ranks, write_csv
else:
    import export, run
    from qwen_extra_report import audit_ranks, write_csv


STOP = re.compile(
    r"\[B300-STOP\] window=(\d+) threshold=(\d+) reason=(\w+) residual_ratio=([0-9.eE+-]+)"
    r" residual_blocks=(\d+) residual_eligible=(\d+) post_peak_sum=(\d+)"
)


def report(folder, out):
    threshold = run.read(folder/"threshold.json")["threshold"]
    done, = (folder/"runs").glob("*/done.json")
    row, outputs, _ = export.read_run(done)
    if (row["suite"],row["scenario"],row["requests"],row["input_len"],row["output_len"],
        row["concurrency"]) != ("main","prover",4096,1024,32,128):
        raise ValueError("Unexpected reference stream")
    audit_ranks(done.parent/"server.log",row)
    observations = {}
    for line in (done.parent/"server.log").read_text(errors="replace").splitlines():
        if match := STOP.search(line):
            window, value, reason, ratio, blocks, eligible, peaks = match.groups()
            if " EP0]" not in line or int(value)!=threshold or int(window) in observations:
                raise ValueError("Invalid threshold evidence")
            observations[int(window)] = (reason,float(ratio),int(blocks),int(eligible),int(peaks))
    if len(observations)!=row["searches"]:
        raise ValueError("Missing a search outcome")
    windows = export.window_rows(done.parent,row)
    result = []
    for record in windows:
        window = dict(zip(export.WINDOW_FIELDS,record))
        evidence = observations.get(window["window"])
        if bool(evidence)!=bool(window["steps"]):
            raise ValueError("Mismatch search/stop record")
        window["method"]=f"stop-{threshold}"
        window["threshold_blocks"]=threshold
        for k,v in zip(("stop_reason","simulated_residual_ratio","simulated_remaining_blocks",
                        "simulated_eligible_layers","simulated_post_peak_sum"),evidence or (None,)*5):
            window[k]=v
        result.append(window)
    ref=folder.parent/"q235-02/runs"
    pairs=[]
    for baseline,m in (("identity","identity"),("default-1","aero")):
        control, other, _ = export.read_run(ref/f"main-prover-01-{m}/done.json")
        if any(row[k]!=control[k] for k in export.CONDITION if k!="code_sha"):
            raise ValueError("Historical configuration differs")
        matches=sum(a==b for a,b in zip(outputs,other))
        pairs.append(dict(baseline=baseline,baseline_code=control["code_sha"],
            baseline_req_s=control["requests_per_s"],baseline_p95_ttft_ms=control["p95_ttft_ms"],
            change_req_s_pct=100*(row["requests_per_s"]/control["requests_per_s"]-1),
            change_p95_pct=100*(row["p95_ttft_ms"]/control["p95_ttft_ms"]-1),
            matching_requests=matches))
        row[baseline+"_matches"]=matches
        row[baseline+"_throughput_change_pct"]=pairs[-1]["change_req_s_pct"]
    row["method"]=f"stop-{threshold}"
    row["threshold_blocks"]=threshold
    row["budget_stops"]=sum(v[0]=="budget" for v in observations.values())
    row["queue_exhausted_stops"]=sum(v[0]=="queue_exhausted" for v in observations.values())
    if row["budget_stops"]+row["queue_exhausted_stops"]!=row["searches"]:
        raise ValueError("Unknown search stop reason")
    row["max_simulated_residual_ratio"]=max(v[1] for v in observations.values())
    row["max_simulated_remaining_blocks"]=max(v[2] for v in observations.values())
    out.mkdir(exist_ok=False,parents=True)
    write_csv(out/"summary.csv",row.keys(),[row.values()])
    write_csv(out/"pairs.csv",pairs[0].keys(),[r.values() for r in pairs])
    write_csv(out/"windows.csv",result[0].keys(),[r.values() for r in result])
    print({k:v for k,v in row.items() if k in ("method","requests_per_s","duration_s","elapsed_s",
              "mean_ttft_ms","p95_ttft_ms","sampled_forwards","searches","candidate_checks",
              "commits","committed_pairs","host_ms","staging_skips","budget_stops","queue_exhausted_stops",
              "max_simulated_residual_ratio","max_simulated_remaining_blocks")
           or k.endswith("_matches") or k.endswith("_throughput_change_pct")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report(args.folder,args.out)
