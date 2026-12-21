"""Combine stop-threshold trials and classify each actual search termination."""
import argparse
import csv
from pathlib import Path
from collections import Counter

if __package__:
    from .qwen_extra_report import write_csv
else:
    from qwen_extra_report import write_csv


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def report(results, out):
    old=results/"q235-02"
    old_rows=[r for r in read(old/"summary.csv")
              if r["suite"]=="main" and r["scenario"]=="prover" and r["method"] in ("identity","aero")]
    identity,= [r for r in old_rows if r["method"]=="identity"]
    default,= [r for r in old_rows if r["method"]=="aero"]
    historical_match,=[r for r in read(old/"pairs.csv")
        if r["scenario"]=="prover" and r["suite"]=="main" and r["method"]=="aero" and r["baseline"]=="identity"]
    fields=("requests","concurrency","input_len","output_len","workload_sha256",
            "model_revision","index_sha256","ep","staging_mib","model_backend")
    detail=[]
    summaries=[]
    for label,row,folder in [
        ("identity",identity,old),
        ("stop-0",read(results/"q235-stop-0-01/summary.csv")[0],results/"q235-stop-0-01"),
        ("default-1",default,old),
        ("stop-2",read(results/"q235-stop-2-01/summary.csv")[0],results/"q235-stop-2-01"),
    ]:
        if any(row[k]!=identity[k] for k in fields):
            raise ValueError("Incomparable archived stream")
        local=[]
        if label!="identity":
            for w in read(folder/"windows.csv"):
                if w["scenario"]!="prover" or w["suite"]!="main" or not int(w["steps"]):
                    continue
                if label=="default-1":
                    category=("historical_budget_reached" if int(w["steps"])==300
                              else "historical_queue_exhausted_residual_unknown")
                elif w["stop_reason"]=="budget":
                    category="budget"
                elif w["stop_reason"]=="queue_exhausted":
                    category=("queue_exhausted_above_threshold" if int(w["simulated_eligible_layers"])
                              else "queue_exhausted_all_within_threshold")
                else:
                    raise ValueError("Unexpected search stop reason")
                local.append(dict(method=label,window=w["window"],steps=w["steps"],
                    checks=w["checks"],planned_pairs=w["planned_pairs"],category=category,
                    residual_ratio=w.get("simulated_residual_ratio",""),
                    residual_eligible=w.get("simulated_eligible_layers",""),
                    residual_blocks=w.get("simulated_remaining_blocks","")))
        if len(local)!=int(row["searches"]) or sum(int(r["checks"]) for r in local)!=int(row["candidate_checks"]):
            raise ValueError("Incomplete search classification")
        detail.extend(local)
        category=Counter(r["category"] for r in local)
        item=dict(method=label,session=folder.name,code_sha=row["code_sha"])
        for key in ("requests_per_s","duration_s","elapsed_s","mean_ttft_ms","p95_ttft_ms",
                    "sampled_forwards","searches","candidate_checks","commits","committed_pairs",
                    "staging_skips","host_ms"):
            item[key]=row[key]
        item["identity_matches"]=(identity["requests"] if label=="identity" else
            historical_match["matching_requests"] if label=="default-1" else row["identity_matches"])
        item["default_matches"]=(default["requests"] if label=="default-1" else
            historical_match["matching_requests"] if label=="identity" else row["default-1_matches"])
        item["identity_change_pct"]=100*(float(row["requests_per_s"])/float(identity["requests_per_s"])-1)
        item["default_change_pct"]=100*(float(row["requests_per_s"])/float(default["requests_per_s"])-1)
        for key in ("budget","queue_exhausted_above_threshold","queue_exhausted_all_within_threshold",
                    "historical_budget_reached","historical_queue_exhausted_residual_unknown"):
            item[key]=category[key]
        summaries.append(item)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"summary.csv",summaries[0].keys(),[r.values() for r in summaries])
    write_csv(out/"windows.csv",detail[0].keys(),[r.values() for r in detail])
    for item in summaries:
        print(item["method"],item["searches"],item["commits"],item["committed_pairs"],
              item["budget"],item["queue_exhausted_above_threshold"],item["queue_exhausted_all_within_threshold"],
              item["historical_budget_reached"],item["historical_queue_exhausted_residual_unknown"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("B300/results"))
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report(args.results,args.out)
