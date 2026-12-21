"""Visualize a complete drained two-domain comparison and aligned AERO events."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS=("identity","aero","static","eplb")
LABELS=("Identity","AERO","Static EPLB","Dynamic EPLB")
COLORS=("#8392a6","#087f72","#4d5ba6","#bd6024")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(root,out):
    summary={r["method"]:r for r in read(root/"summary.csv")}
    pairs=read(root/"pairs.csv")
    if set(summary)!=set(METHODS) or len(pairs)!=6 or any(int(r["matching_requests"])!=8192 for r in pairs):
        raise ValueError("Need all four accepted methods")
    seg={(r["method"],r["domain"],r["part"]):r for r in read(root/"segments.csv")}
    windows={int(r["window"]):r for r in read(root/"windows.csv") if r["method"]=="aero"}
    events=read(root/"events.csv")
    if any(not r["sent_low"] or not r["sent_high"] for r in events):
        raise ValueError("Event timeline is not aligned")

    fig,axes=plt.subplots(2,2,figsize=(12.6,7.8),layout="constrained")
    a,b,c,d=axes.flat
    x=np.arange(3)
    for i,(method,label,color) in enumerate(zip(METHODS,LABELS,COLORS)):
        shift=(i-1.5)*.19
        rates=[float(summary[method]["requests_per_s"]),
               float(seg[method,"prover","all"]["requests_per_s"]),
               float(seg[method,"book","all"]["requests_per_s"])]
        a.bar(x+shift,rates,width=.18,color=color,label=label)
        p95=[float(summary[method]["p95_ttft_ms"])/1000,
             float(seg[method,"book","first256"]["p95_ttft_ms"])/1000,
             float(seg[method,"book","remaining3840"]["p95_ttft_ms"])/1000]
        b.bar(x+shift,p95,width=.18,color=color,label=label)
    a.set_xticks(x,["Full stream","Prover","BookCorpus"])
    a.set_title("Service throughput (requests/s)",loc="left",fontweight="bold")
    a.set_ylim(0, max(float(r["requests_per_s"]) for r in seg.values())*1.30)
    a.legend(frameon=False,ncol=2,loc="upper left",fontsize=8)
    b.set_xticks(x,["Full stream","Book first 256","Book remaining"])
    b.set_title("P95 time to first token (s)",loc="left",fontweight="bold")

    state_colors={"QUIET":"#57928c","TRACK":"#50629d","RECOVER":"#c36530"}
    measured=[]
    for e in events:
        window=windows.get(int(e["window"]))
        if e["event"]=="evaluation" and window and window["demand_change"]:
            measured.append((e,float(window["demand_change"])))
    for state,color in state_colors.items():
        selected=[(int(e["sent_low"]),int(e["sent_high"]),v) for e,v in measured if e["state"]==state]
        if selected:
            lo,hi,values=np.array(selected).T
            c.errorbar((lo+hi)/2,values,xerr=(hi-lo)/2,fmt="o",ms=4,c=color,capsize=1.5,label=state)
    c.set_yscale("symlog",linthresh=.0001)
    c.legend(frameon=False,fontsize=8,loc="upper left")
    c.set_title("AERO measured demand change (d)",loc="left",fontweight="bold")
    commits=[r for r in events if r["event"]=="commit"]
    for r in commits:
        lo,hi,count=int(r["sent_low"]),int(r["sent_high"]),int(r["pairs"])
        d.errorbar((lo+hi)/2,count,xerr=(hi-lo)/2,fmt="o",color=COLORS[1],capsize=3)
    d.set_title("AERO actual committed exchange pairs",loc="left",fontweight="bold")
    d.set_ylim(0,360)
    for ax in (c,d):
        ax.axvline(4096,c="#526577",ls="--",lw=1)
        ax.axvline(4352,c="#a5b0ba",ls=":",lw=1)
        ax.text(2000,.94,"Prover",transform=ax.get_xaxis_transform(),ha="center",fontsize=9)
        ax.text(6144,.94,"BookCorpus",transform=ax.get_xaxis_transform(),ha="center",fontsize=9)
        ax.set_xlim(0,8192)
        ax.set_xticks([0,2048,4096,6144,8192])
        ax.set_xlabel("Cumulative client requests sent")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
        ax.tick_params(labelsize=9)
    fig.suptitle("Qwen3-235B-A22B-FP8 · One drained Prover → BookCorpus transition\n"
                 "4,096 + 4,096 requests · 1,024 / 1 tokens · C128 · EP8",fontsize=15,fontweight="bold",color="#203b50")
    fig.supxlabel("One independently launched run per method. Event ranges are one-second bounds; Book cohorts can overlap.",fontsize=9,color="#47647b")
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("B300/results/q235-prover-book-01"))
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.results,a.out)
