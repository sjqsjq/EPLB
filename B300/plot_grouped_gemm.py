"""Plot grouped FP8 projection latency from the two sanitized server sweeps."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def plot(root,out):
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.5),layout="constrained",
                         gridspec_kw={"width_ratios":[1.25,1]})
    ink,teal,orange,blue="#203b50","#087f72","#ba6327","#4d5ba6"
    for i,(session,title) in enumerate([
        ("q235-grouped-gemm-01","Gate + up   ·   N=3,072, K=4,096"),
        ("q235-grouped-gemm-02","Down   ·   N=4,096, K=1,536"),
    ]):
        rows=read(root/session/"summary.csv")
        uniform=sorted([r for r in rows if r["kind"]=="uniform"],key=lambda r:int(r["raw_rows"]))
        if len(uniform)!=22 or len(rows)!=34:
            raise ValueError("Incomplete sweep")
        x=np.array([int(r["raw_rows"])/16 for r in uniform])
        y=np.array([float(r["median_us"]) for r in uniform])
        lo=np.array([float(r["min_us"]) for r in uniform])
        hi=np.array([float(r["max_us"]) for r in uniform])
        a=axes[i,0]
        a.errorbar(x,y,yerr=[y-lo,hi-y],fmt="o",ms=3.5,c=teal,label="Measured median and range",capsize=2)
        for key,color,style,label in [("raw_rows",orange,"--","Raw-row linear fit"),
                                     ("aligned_rows",blue,"-","Aligned-row linear fit")]:
            v=np.array([int(r[key]) for r in uniform])
            b=np.linalg.lstsq(np.column_stack((np.ones(len(v)),v)),y,rcond=None)[0]
            p=b[0]+b[1]*v
            r2=1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)
            xx=np.arange(1,513)
            vv=xx*16 if key=="raw_rows" else np.ceil(xx/128)*128*16
            a.plot(xx,b[0]+b[1]*vv,color=color,ls=style,lw=1.55,
                   label=f"{label}   R²={r2:.3f}",zorder=0)
        for v in (128,256,384):
            a.axvline(v,color="#d2dce4",lw=0.7,zorder=-1)
        a.set_title(title,loc="left",fontsize=11,fontweight="bold")
        a.set_ylabel("Kernel time (µs)")
        a.set_xlabel("True tokens per expert · 16 active experts" if i else "True tokens per expert")
        a.legend(frameon=False,fontsize=8,loc="upper left")
        b=axes[i,1]
        totals=[64,128,192,256]
        for j,(prefix,color,label,mark) in enumerate([
            ("balanced",teal,"Balanced, 16 active","o"),
            ("alternating",orange,"Alternating, 16 active","s"),
            ("half_active",blue,"8 active groups","^"),
        ]):
            data=[next(r for r in rows if r["point"]==f"{prefix}_{t}") for t in totals]
            xx=np.arange(4)+(j-1)*0.12
            med=np.array([float(r["median_us"]) for r in data])
            lower=np.array([float(r["min_us"]) for r in data])
            upper=np.array([float(r["max_us"]) for r in data])
            b.errorbar(xx,med,yerr=[med-lower,upper-med],fmt=mark,c=color,capsize=2,
                       label=label,ms=5)
        b.set_xticks(np.arange(4),[f"{16*t:,}" for t in totals])
        b.set_title("Same total raw rows",loc="left",fontsize=11,fontweight="bold")
        b.set_xlabel("Total true expert-token rows")
        b.set_ylabel("Kernel time (µs)")
        b.legend(frameon=False,fontsize=8,loc="upper left")
        for ax in (a,b):
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",color="#e4eaf0",lw=.7)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8)
    fig.suptitle("Qwen3-235B-A22B-FP8 dimensions · DeepGEMM grouped contiguous FP8\n"
                 "Single allocated GPU · 128-row alignment · 7 CUDA-event samples, 20 launches each",
                 fontsize=14,fontweight="bold",color=ink)
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--results",type=Path,default=Path("B300/results"))
    args=parser.parse_args()
    plot(args.results,args.out)
