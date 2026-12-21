"""Plot measured Qwen stage-wise route correlations from task aggregates."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root, out):
    with (root/"windows.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (root/"summary.csv").open() as f:
        summary={r["task"]:r for r in csv.DictReader(f)}
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.3),layout="constrained",
                         gridspec_kw={"width_ratios":[2.4,1]})
    palette=["#087f72","#bd6024","#4d5ba6"]
    all_rhos=[]
    for index,(task,label,color) in enumerate(zip(("arc-c","obqa","gsm8k"),
                            ("ARC-C","OBQA","GSM8K"),palette)):
        selected=sorted((r for r in rows if r["task"]==task),key=lambda r:int(r["layer"]))
        if [int(r["layer"]) for r in selected]!=list(range(94)):
            raise ValueError("Missing or duplicate MoE layers")
        rhos=np.array([float(r["spearman"]) for r in selected])
        if abs(rhos.mean()-float(summary[task]["mean_spearman"]))>1e-10:
            raise ValueError("Layer mean mismatch")
        axes[0].plot(range(94),rhos,label=f"{label}  (mean {rhos.mean():.3f})",color=color,lw=1.4)
        axes[1].scatter(np.full_like(rhos,index,dtype=float)+np.random.default_rng(42+index).uniform(-.12,.12,len(rhos)),
                        rhos,s=13,alpha=.35,c=color,linewidths=0)
        axes[1].plot([index-.20,index+.20],[np.median(rhos)]*2,color=color,lw=2.5)
        all_rhos.extend(rhos)
    for ax in axes:
        ax.set_ylim(max(0,min(all_rhos)-.045),min(1,max(all_rhos)+.04))
        ax.grid(axis="y",alpha=.24)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_xlabel("MoE layer (0-indexed)")
    axes[0].set_ylabel("Spearman rank correlation")
    axes[0].legend(frameon=False,loc="lower left",fontsize=9)
    axes[0].set_title("Prefill vs. decode expert-count ranks",loc="left",fontweight="bold")
    axes[1].set_xticks(range(3),["ARC-C","OBQA","GSM8K"])
    axes[1].set_title("94 layers per task",loc="left",fontweight="bold")
    axes[1].set_ylabel("Spearman rank correlation")
    fig.suptitle("Qwen3-235B-A22B-FP8 · Identity EP8 · 32 requests per task · 64 output tokens",
                 fontsize=14,fontweight="bold",color="#203b50")
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--results",type=Path,default=Path("B300/results/q235-pd-short-01"))
    a=p.parse_args()
    plot(a.results,a.out)
