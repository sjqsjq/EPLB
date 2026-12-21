"""Standalone FP8 grouped gate-up benchmark fallback if the remote entry is unavailable."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
import random

import numpy as np
import torch
import deep_gemm
from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0


def points():
    balanced = [1,32,64,96,120,127,128,129,136,160,192,224,248,255,256,257,
                264,288,320,384,385,512]
    rows = [("uniform",f"uniform_{x}",[x]*16) for x in balanced]
    for uniform in [64,128,192,256]:
        rows.append(("same_total",f"balanced_{uniform}",[uniform]*16))
        rows.append(("same_total",f"alternating_{uniform}",[1,2*uniform-1]*8))
        rows.append(("same_total",f"half_active_{uniform}",[0,2*uniform]*8))
    return rows


def main(args):
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    n,k=(3072,4096) if args.projection=="gateup" else (4096,1536)
    alignment=deep_gemm.get_mk_alignment_for_contiguous_layout()
    weight=torch.arange(1,17,device="cuda",dtype=torch.float32)[:,None,None].expand(16,n,k).to(torch.float8_e4m3fn).contiguous()
    weight_scale=transform_scale_ue8m0(torch.ones((16,n//128,k//128),device="cuda"),mn=n)
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(projection=args.projection,n=n,k=k,groups=16,alignment=alignment,
                  backend="DeepGEMM m_grouped_fp8_gemm_nt_contiguous",
                  torch=torch.__version__,deepgemm_sha256=hashlib.sha256(
                      (Path(deep_gemm.__file__).parent/"deep_gemm_cpp.abi3.so").read_bytes()).hexdigest(),
                  warmup=10,repeats=7,launches_per_repeat=20,seed=42)
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    configurations=points()
    random.Random(42).shuffle(configurations)
    summaries=[]
    with (args.out/"raw.jsonl").open("x") as raw:
        for kind,label,counts in configurations:
            padded=[math.ceil(c/alignment)*alignment for c in counts]
            m=sum(padded)
            # Padding receives the same expert ID, but zero activation.
            expert=torch.tensor([e for e,c in enumerate(padded) for _ in range(c)],device="cuda",dtype=torch.int32)
            active=torch.tensor([j<c for c,p in zip(counts,padded) for j in range(p)],device="cuda")
            a=active.to(torch.bfloat16)[:,None].expand(m,k).to(torch.float8_e4m3fn).contiguous()
            scale=transform_scale_ue8m0(torch.ones((m,k//128),device="cuda"),mn=m)
            out=torch.empty((m,n),device="cuda",dtype=torch.bfloat16)
            def launch():
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous((a,scale),(weight,weight_scale),out,expert)
            for _ in range(10): launch()
            torch.cuda.synchronize()
            expected=(expert.float()+1)*k*active
            if not (out.float()==expected[:,None]).all().item():
                raise ValueError(f"Grouped output mismatch for {label}")
            samples=[]
            for rep in range(7):
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20): launch()
                end.record()
                end.synchronize()
                value=start.elapsed_time(end)*1000/20
                samples.append(value)
                print(json.dumps(dict(kind=kind,point=label,counts=counts,padded=padded,
                                      repeat=rep,us=value)),file=raw,flush=True)
            row=dict(kind=kind,point=label,raw_rows=sum(counts),aligned_rows=m,
                     active_experts=sum(c>0 for c in counts),median_us=statistics.median(samples),
                     min_us=min(samples),max_us=max(samples))
            summaries.append(row)
            print(label,m,row["median_us"],flush=True)
    with (args.out/"summary.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    uniform=[r for r in summaries if r["kind"]=="uniform"]
    fit=[]
    y=np.array([r["median_us"] for r in uniform])
    for field in ("raw_rows","aligned_rows"):
        design=np.column_stack((np.ones(len(y)),[r[field] for r in uniform]))
        b=np.linalg.lstsq(design,y,rcond=None)[0]
        estimate=design@b
        fit.append(dict(metric=field,intercept_us=float(b[0]),slope_us_per_row=float(b[1]),
                        r_squared=float(1-((y-estimate)**2).sum()/((y-y.mean())**2).sum()),
                        rmse_us=float(np.sqrt(np.mean((y-estimate)**2)))))
    (args.out/"fit.json").write_text(json.dumps(fit,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--projection",choices=("gateup","down"),required=True)
    main(p.parse_args())
