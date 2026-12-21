"""Check stopping thresholds on recorded windows and short-task padding proxies."""
import argparse
import inspect
from pathlib import Path
import numpy as np
import torch

if __package__:
    from .qwen_window_holdout import load_windows, write_table
    from .qwen_window_compare import planner, remap
else:
    from qwen_window_holdout import load_windows, write_table
    from qwen_window_compare import planner, remap


def planner_at(threshold):
    source=inspect.getsource(planner)
    anchors = ("remaining > 1", "peak - stats.lower_bounds[layer] >= 2 * block")
    if any(source.count(a)!=1 for a in anchors):
        raise ValueError("Planner threshold definition changed")
    updated=source.replace(anchors[0],f"remaining > {threshold}").replace(
        anchors[1],f"peak - stats.lower_bounds[layer] >= {threshold+1} * block")
    env=dict(planner.__dict__)
    exec(compile(updated,"threshold_precheck","exec"),env)
    return env["build_swap_plan"],env["compute_headroom"]


def evaluate_rows(kind,label,work,mapping,blocks):
    rows=[]
    for threshold in (0,1,2):
        search,metrics=planner_at(threshold)
        plan=search(work,mapping,8,blocks,300)
        before=metrics(work,8,blocks)
        residual=metrics(remap(work,mapping,plan.placement),8,blocks)
        rows.append(dict(kind=kind,task_or_window=label,threshold=threshold,
                         search_steps=plan.steps,checks=plan.checks,planned_pairs=len(plan.swaps),
                         original_peak_sum=int(before.gpu_loads.max(1).sum()),
                         residual_peak_sum=int(residual.gpu_loads.max(1).sum()),
                         residual_eligible=int(residual.eligible.sum()),
                         residual_max_ratio=float(residual.ratios.max())))
    return rows


def prefill_proxy(folder):
    by_forward={}
    for path in folder.glob("*.pt"):
        for row in torch.load(path,map_location="cpu",weights_only=True)["records"]:
            if row["capture_mode"]!="EXTEND":
                continue
            fid=row["forward_pass_id"]
            table=row["global_physical_count"].numpy()
            by_forward.setdefault(fid,np.zeros((94,128),dtype=np.int64))
            by_forward[fid]+=table
    if not by_forward:
        raise ValueError("Missing Prefill records")
    return sum((x+127)//128*128 for x in by_forward.values())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--pd",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    windows,digest=load_windows(a.calibration)
    rows=[]
    for i,w in enumerate(windows,1):
        rows.extend(evaluate_rows("recorded_padded",i,w["padded"],w["mapping"],w["blocks"]))
    identity=np.broadcast_to(np.arange(128),(94,128))
    for task in ("arc-c","obqa","gsm8k"):
        rows.extend(evaluate_rows("computed_padding_proxy",task,prefill_proxy(a.pd/task),identity,128))
    a.out.mkdir(parents=True,exist_ok=False)
    write_table(a.out/"windows.csv",rows)
    print("calibration SHA-256",digest)
