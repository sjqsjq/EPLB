#!/usr/bin/env python3
"""Offline sensitivity analysis of the frozen, drained Qwen Prover/BookCorpus stream."""
import argparse
import csv
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import statistics

N, HALF = 8192, 4096
CUTS = (0, 256, 512, 768, 1024)
FROZEN = "0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40"
TRIAL = re.compile(r"prefill-prover_book-01-(identity|static|eplb|aero)")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    check(type(x) in (int,float) and math.isfinite(x) and x >= 0, "Bad time or count")
    return x


def sha(s, n=64):
    check(isinstance(s,str) and re.fullmatch(f"[0-9a-f]{{{n}}}",s), "Invalid SHA")
    return s


def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def pct(sorted_values, p):
    return sorted_values[(len(sorted_values)*p + 99)//100 - 1]


def find(roots):
    trials=set()
    for root in roots:
        root=root.resolve()
        check(root.exists(), f"Missing input {root}")
        if root.is_file():
            check(root.name in ("done.json","requests.jsonl","summary.json"), "Expected trial file")
            root=root.parent
        hits=[root] if TRIAL.fullmatch(root.name) else [
            f.parent for f in root.rglob("done.json") if TRIAL.fullmatch(f.parent.name)]
        check(hits, f"No completed two-domain trials under {root}")
        trials.update(p.resolve() for p in hits)
    return sorted(trials)


def load(path):
    d,s = read(path/"done.json"),read(path/"summary.json")
    method, c = d["method"],s["concurrency"]
    check(TRIAL.fullmatch(path.name)[1] == method and d["suite"]=="prefill"
          and d["block"]==1 and d["ep"]==8 and d["model_id"]=="q235"
          and d["audit"]["active"] is True, "Unexpected method, model or service")
    check(type(c) is int and 0<c<=HALF and s["valid"] is True and s["errors"]==s["unsubmitted"]==0
          and s["completed"]==s["requests"]==N and s["probes"]==0, "Incomplete client run")
    for key,expected in dict(scenario="prover_book",input_len=1024,output_len=1,count=N,concurrency=c).items():
        check(d[key]==s[key]==expected, "Run/config disagreement: "+key)
    duration=number(s["duration_s"])
    check(duration>0 and math.isclose(number(s["requests_per_s"])*duration,N,rel_tol=1e-6)
          and math.isclose(number(s["output_tokens_per_s"])*duration,N,rel_tol=1e-6),
          "Summary throughput disagrees with client clock")
    variant=path.parent.parent/"variant.json"
    flags, patch = {}, ""
    if variant.is_file():
        v=read(variant)
        flags,patch=v["flags"],sha(v["patch_sha256"])
        check(v["concurrency"]==c and method=="aero" and
              all(x in ("0","1") for x in flags.values()), "Variant mismatch")
    elif "-ipc-" in path.parent.parent.name:
        raise ValueError("Missing variant.json for IPC arm")
    diagnostic=flags.get("AERO_VERIFY_MIGRATION_BYTES")=="1" or flags.get("AERO_FIRST_WAVE_TRACE")=="1"
    if method=="aero":
        a=d["audit"]
        check(a["migration_outcome"] in ("committed","policy_noop") and a["staging_skips"]==0
              and a["issued_pairs"]==a["committed_pairs"] and a["issued_plans"]==a["commits"],
              "Incomplete migration evidence")
    if method=="eplb":
        check(d["audit"]["eplb_updates"]>0, "Missing EPLB update")
    flag_names=("AERO_PREPARE_INDICES","AERO_REUSE_IPC","AERO_IPC_CACHE_ROUND",
                "AERO_FORWARD_EVENT","AERO_PREBUILD_IPC","AERO_VERIFY_MIGRATION_BYTES","AERO_PROFILE_MIGRATION",
                "AERO_FIRST_WAVE_TRACE")
    enabled=[k[5:].lower() for k in flag_names if flags.get(k)=="1"]
    enabled=[f for f in enabled if f!="profile_migration"]
    label=("ipc-"+"+".join(enabled) if enabled else "ipc-off") if flags else "original"
    manifest=path.parent.parent/"manifest.json"
    if manifest.is_file():
        check(read(manifest)["code_sha"]==d["code_sha"], "Manifest code revision mismatch")
    events, outputs, ordered, queue = [],[],[],[]
    first_book=last_prover=peak=0
    with (path/"requests.jsonl").open() as src:
        for i,line in enumerate(src):
            r=json.loads(line)
            phase=i//HALF
            domain="book" if phase else "prover"
            check(i<N and "error" not in r and (r["index"],r["phase"],r["domain"],r["input_tokens"],
                  r["output_tokens"])==(i,phase,domain,1024,1), f"Bad request {i}")
            start,end,t=map(number,(r["start_s"],r["end_s"],r["ttft_ms"]))
            check((not events or events[-1][0]<=start) and start<end<=duration+1e-6
                  and t<=(end-start)*1000+1e-5, f"Bad timing/order at {i}")
            while queue and queue[0]<=start:
                heapq.heappop(queue)
            heapq.heappush(queue,end)
            peak=max(peak,len(queue))
            check(peak<=c, "Observed concurrency exceeds the setting")
            if i<HALF: last_prover=max(last_prover,end)
            elif i==HALF: first_book=start
            events.append((start,end,t))
            ordered.append([i,phase,domain,sha(r["input_sha256"]),1])
            outputs.append(sha(r["output_sha256"]))
    check(len(events)==N and first_book>=last_prover, "Truncated stream or overlapping domains")
    check(digest(ordered)==s["workload_sha256"]==FROZEN and digest(outputs)==s["outputs_sha256"]
          and len({x[3] for x in ordered})==s["unique_inputs"], "Input/output checksum mismatch")
    ttft=sorted(x[2] for x in events)
    check(math.isclose(statistics.mean(ttft),number(s["mean_ttft_ms"]))
          and math.isclose(pct(ttft,95),number(s["p95_ttft_ms"])), "TTFT summary mismatch")
    meta=dict(concurrency=c,method=method,variant=label,diagnostic=int(diagnostic),
              code_sha=sha(d["code_sha"],40),patch_sha256=patch,flags_sha256=digest(sorted(flags.items())),
              model_revision=sha(d["model_revision"],40),index_sha256=sha(d["index_sha256"]),
              backend=d["model_backend"],staging_mib=number(d["staging_mib"]),
              peak_inflight=peak,drain_gap_ms=1000*(first_book-last_prover))
    check(meta["backend"]=="deepep-fp8","Unexpected model backend")
    return meta,events,outputs,duration


def measure(events, k, *, duration=None):
    """Input-prefix rates and completion-rank rates have different request populations."""
    n=len(events)
    check(0<=k<n,"Bad trim")
    keep=events[k:]
    ts=sorted(x[2] for x in keep)
    full=duration is not None
    first=keep[0][0]
    last=max(x[1] for x in keep)
    begin=0.0 if full and k==0 else first
    finish=duration if full and k==0 else last
    end_times=sorted(x[1] for x in events)
    cut=end_times[k-1] if k else begin
    final=finish if not k else end_times[-1]
    # Completions sharing the cutoff timestamp have no unique order. Keep both
    # the rank-based count and the count strictly after the boundary visible.
    after=sum(x>cut for x in end_times)
    span=final-cut
    return dict(drop=k,requests=n-k,first_send_s=first,last_completion_s=last,
                start_s=begin,finish_s=finish,span_s=finish-begin,requests_per_s=(n-k)/(finish-begin),
                dropped_still_inflight_at_first_send=sum(x[1]>first for x in events[:k]),
                mean_ttft_ms=statistics.mean(ts),**{f"p{p}_ttft_ms":pct(ts,p) for p in (50,90,95,99)},
                completion_start_s=cut,completion_finish_s=final,completion_span_s=span,
                remaining_by_rank=n-k,completed_strictly_after_cut=after,
                ties_after_k=n-k-after,inflight_at_completion_cut=sum(a<=cut<b for a,b,_ in events),
                completion_rate_req_s=(n-k)/span if span>0 else None,
                strictly_later_rate_req_s=after/span if span>0 else None)


def analyze(roots,out):
    check(not out.exists(),"Use a fresh output directory")
    arms=[]
    controls={}
    for i,path in enumerate(find(roots),1):
        try:
            m,e,o,d=load(path)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            raise ValueError(f"Trial {path}: {exc}") from exc
        m={"trial":f"T{i:03d}",**m}
        key=tuple(m[k] for k in ("concurrency","model_revision","index_sha256","backend","staging_mib"))
        if m["method"]=="identity":
            check(key not in controls or controls[key][1]==o,"Different Identity outputs for the same setting")
            controls.setdefault(key,(m["trial"],o))
        arms.append((m,e,o,d,key))
    tables={"main":[],"domains":[],"checks":[],"diagnostics":[]}
    for meta,events,outputs,duration,key in arms:
        ref,expected=controls.get(key,("",None))
        matches=sum(a==b for a,b in zip(outputs,expected)) if expected is not None else None
        status=("host_trace" if "first_wave_trace" in meta["variant"] else
                "byte_audit" if meta["diagnostic"] else
                "missing_identity" if expected is None else "output_mismatch" if matches!=N else "matched")
        meta.update(identity_trial=ref,matching_requests=matches,status=status)
        tables["checks"].append(dict(**meta,workload_sha256=FROZEN,client_duration_s=duration))
        for scope,a,b in (("full",0,N),("prover",0,HALF),("book",HALF,N)):
            name="main" if scope=="full" else "domains"
            if status in ("byte_audit","host_trace","output_mismatch"): name="diagnostics"
            for k in CUTS:
                row=measure(events[a:b],k,duration=duration if scope=="full" else None)
                tables[name].append(dict(**meta,scope=scope,first_index=a+k,last_index=b-1,**row))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        if not rows: continue
        with (out/(name+".csv")).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (out/"README.md").write_text("""# Prefix sensitivity of a drained Prover to BookCorpus trial

All timestamps are seconds from the start of the original client clock. Request indices are zero-based.
main.csv removes only k initial Prover submissions and retains all BookCorpus requests and the inter-domain drain.
At k=0 throughput uses the exact client duration. For k>0 it uses retained submissions from their first send through their last completion.
domains.csv applies k independently to each domain. Domain rates use first send through last completion. Do not add the two rates or their durations.
The latency cohort is always the retained submission suffix. TTFT percentiles use nearest rank.
Dropped requests still running at the first retained send are counted. Removing rows cannot undo their effects on the GPU, planner or queue.
completion_rate_req_s uses the kth completion within the scope and its final completion, with n-k events remaining by rank. At k=0 it uses the untrimmed rate.
This second measurement includes requests already in flight and may involve different request IDs across trials.
Ties at the cutoff have an additional strictly-later rate. Empty rate fields indicate a zero time span.
checks.csv reports whole-stream agreement against a matching Identity at the same concurrency. Include its session to enable verification.
Rows with missing_identity are descriptive only. Byte-audit trials, host-clock tracing and any output mismatches appear in diagnostics.csv only.
Code and patch revisions stay separate. These are slices of existing runs and do not constitute independent replications.
""")
    print(f"Validated {len(arms)} trials, {len(tables['main'])} full-stream rows, "
          f"{len(tables['domains'])} domain rows, {len(tables['diagnostics'])} diagnostic rows")
    for m,*_ in arms:
        print(m["trial"],m["concurrency"],m["method"],m["variant"],m["status"])
    return tables


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots",nargs="+",type=Path,help="Private root, session, trial or trial file")
    p.add_argument("--out",required=True,type=Path,help="New aggregate directory")
    a=p.parse_args()
    analyze(a.roots,a.out)
