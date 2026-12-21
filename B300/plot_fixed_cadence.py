"""AERO and fixed-cadence trials, including historical times and all commits."""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(root, out):
    history=read(root/"q235-prefill-01/summary.csv")
    switch=[r for r in history if r["suite"]=="prefill" and r["scenario"]=="switch"]
    groups=[[r for r in switch if r["method"]=="identity"],
            [r for r in switch if r["method"]=="aero"]]
    for method in ("fixed16","fixed32","fixed64"):
        row,=read(root/f"q235-{method}-01/summary.csv")
        if row["method"]!=method or int(row["matches_identity"])!=8192:
            raise ValueError("Invalid fixed-cadence record")
        groups.append([row])
    if [len(g) for g in groups]!=[3,3,1,1,1]:
        raise ValueError("Incomplete data")
    fields=("workload_sha256","model_revision","index_sha256","requests","concurrency","ep","input_len","output_len")
    if len({tuple(r[k] for k in fields) for g in groups for r in g})!=1:
        raise ValueError("Incomparable streams")
    labels=["Identity","AERO","Fixed-16","Fixed-32","Fixed-64"]
    palette=["#8995a5","#087f72","#bb662e","#d19458","#50629d"]
    fig,axes=plt.subplots(2,2,figsize=(11,6.4),layout="constrained")
    for ax,key,title,scale in zip(axes.flat,
        ("requests_per_s","p95_ttft_ms","committed_pairs","host_ms"),
        ("Throughput (requests/s)","P95 time to first token (s)","Committed exchange pairs","Staging + commit host time (s)"),
        (1,.001,1,.001)):
        ranges=[[float(r[key])*scale for r in g] for g in groups]
        centers=[median(v) for v in ranges]
        for i,(v,c) in enumerate(zip(ranges,centers)):
            ax.barh(i,c,color=palette[i],height=.52)
            if len(v)>1: ax.scatter(v,[i-.12,i,i+.12],s=17,c="#152d43",edgecolors="white",linewidths=.6,zorder=3)
            label=f"{c:,.0f}" if key=="committed_pairs" else f"{c:.2f}"
            ax.annotate(label,(max(v),i),xytext=(5,0),textcoords="offset points",va="center",fontsize=9)
        ax.set_xlim(0,max(max(v) for v in ranges)*1.2)
        ax.set_yticks(range(5),labels)
        ax.set_ylim(4.55,-.55)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x",color="#e4eaf0")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9)
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12)
    fig.suptitle("Qwen3-235B-A22B-FP8 · Scheduling cadence · Domain shift\n"
                 "8192 requests · 1024 / 1 tokens · C128 · EP8",
                 fontsize=14,fontweight="bold",color="#203b50")
    fig.supxlabel("Identity/AERO: 3 historical blocks (dots and median). Fixed cadences: one later run each. Host time is not request blocking.",
                  fontsize=9,color="#47647b")
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--results",type=Path,default=Path("B300/results"))
    a=p.parse_args()
    plot(a.results,a.out)
