"""Recover logged KV capacity and sampled pressure from accepted two-domain arms."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import re

if __package__:
    from . import export, run, qwen_prover_book_report as pb
else:
    import export, run, qwen_prover_book_report as pb


RANK = re.compile(r"\bEP([0-7])\]")
WEIGHT = re.compile(r"Load weight end\..*?mem usage=([0-9.]+) GB")
KV = re.compile(r"KV Cache is allocated\. #tokens: (\d+), K size: ([0-9.]+) GB, V size: ([0-9.]+) GB")
SCHED = re.compile(r"max_total_num_tokens=(\d+), chunked_prefill_size=(\d+), max_prefill_tokens=(\d+), max_running_requests=(\d+)")
PRESSURE = re.compile(r"Prefill batch, .*?token usage: ([0-9.]+), #running-req: (\d+), #queue-req: (\d+)")


def read_arm(path, method, *, concurrency=128, verify=pb.verify_service):
    row, _, _ = export.read_run(path/"done.json")
    pb.check(row["method"] == method, "Method differs from the directory")
    verify(path,row,concurrency=concurrency)
    events=pb.timings(path,row)
    meta=run.read(path/"summary.json")
    start=meta["start_unix_ns"]/1e9
    end=meta["end_unix_ns"]/1e9
    ranks={r:dict(weights=[],kv=[],pressure=[]) for r in range(8)}
    config=[]
    for line in (path/"server.log").open(errors="replace"):
        m=RANK.search(line)
        if not m:
            continue
        rank=int(m[1])
        state=ranks[rank]
        if value:=WEIGHT.search(line):
            state["weights"].append(float(value[1]))
        if value:=KV.search(line):
            state["kv"].append((int(value[1]),float(value[2]),float(value[3])))
        if value:=SCHED.search(line):
            config.append(tuple(map(int,value.groups())))
        if value:=PRESSURE.search(line):
            stamp=datetime.strptime(line[1:20],"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            if stamp+1>=start and stamp<=end:
                state["pressure"].append((float(value[1]),int(value[2]),int(value[3])))
    if len(set(config))!=1:
        raise ValueError("Missing or inconsistent scheduler configuration")
    config=config[0]
    details=[]
    for rank,state in ranks.items():
        if len(state["weights"])!=1 or len(state["kv"])!=1 or not state["pressure"]:
            raise ValueError(f"Incomplete rank {rank} pressure/capacity evidence")
        capacity,k,v=state["kv"][0]
        if capacity!=config[0]:
            raise ValueError("KV allocation and scheduler configuration disagree")
        details.append(dict(method=method,rank=rank,load_memory_gb_logged=state["weights"][0],
           kv_pool_tokens=capacity,k_gb_logged=k,v_gb_logged=v,pressure_observations=len(state["pressure"]),
           max_logged_kv_usage=max(x[0] for x in state["pressure"]),
           max_logged_running=max(x[1] for x in state["pressure"]),
           max_logged_queue=max(x[2] for x in state["pressure"])))
    endpoints=sorted([(e[0],1) for e in events]+[(e[1],-1) for e in events])
    active=peak=0
    for _,change in endpoints:
        active+=change
        if active<0:
            raise ValueError("Invalid in-flight intervals")
        peak=max(peak,active)
    if active!=0 or peak>row["concurrency"]:
        raise ValueError("Client concurrency mismatch")
    summary=dict(method=method,requests=row["requests"],configured_concurrency=row["concurrency"],
        client_peak_inflight=peak,client_mean_inflight=sum(e[1]-e[0] for e in events)/row["duration_s"],
        min_kv_pool_tokens=min(x["kv_pool_tokens"] for x in details),
        max_kv_pool_tokens=max(x["kv_pool_tokens"] for x in details),
        max_logged_kv_usage=max(x["max_logged_kv_usage"] for x in details),
        max_logged_per_rank_running=max(x["max_logged_running"] for x in details),
        max_logged_per_rank_queue=max(x["max_logged_queue"] for x in details),
        total_pressure_observations=sum(x["pressure_observations"] for x in details),
        rank0_load_memory_gb_logged=details[0]["load_memory_gb_logged"],
        rank0_k_gb_logged=details[0]["k_gb_logged"],rank0_v_gb_logged=details[0]["v_gb_logged"],
        scheduler_max_total_tokens_logged=config[0],chunked_prefill_size=config[1],
        max_prefill_tokens=config[2],max_running_requests_logged=config[3],
        configured_aero_staging_limit_mib=row["staging_mib"] if method=="aero" else 0,
        measured_staging_peak_mib="",actual_quantized_parameter_bytes="")
    return summary,details


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--concurrency",type=int,default=128)
    a=p.parse_args()
    summary,details=[],[]
    for method in pb.METHODS:
        row,ranks=read_arm(a.folder/"runs"/f"prefill-prover_book-01-{method}",method,concurrency=a.concurrency)
        summary.append(row)
        details.extend(ranks)
    a.out.mkdir(parents=True,exist_ok=False)
    pb.save(a.out/"summary.csv",list(summary[0]),summary)
    pb.save(a.out/"windows.csv",list(details[0]),details)
    for row in summary:
        print(row["method"],row["client_peak_inflight"],round(row["client_mean_inflight"],3),
              row["min_kv_pool_tokens"],row["max_kv_pool_tokens"],row["max_logged_kv_usage"],
              row["max_logged_per_rank_running"],row["max_logged_per_rank_queue"],row["total_pressure_observations"])
