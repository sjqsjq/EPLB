"""Plot the two single-arm controls and all three historical full-policy runs."""
import argparse
import csv
from pathlib import Path
from statistics import median


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(root):
    history = root / "q235-prefill-01"
    def switch(r):
        return r["method"]=="aero" and r["suite"]=="prefill" and r["scenario"]=="switch"
    primary = [r for r in rows(history/"summary.csv") if switch(r)]
    windows = [r for r in rows(history/"windows.csv") if switch(r)]
    if sorted(r["block"] for r in primary)!=["1","2","3"]:
        raise ValueError("Require all three historical blocks")
    for row in primary:
        values = [float(w["worst_padded_ratio"]) for w in windows if w["block"]==row["block"]]
        if len(values)!=int(row["windows"]):
            raise ValueError("Missing historical windows")
        row["max_worst_ratio"]=max(values)
    groups = [primary]
    for name in ("fixed16","half"):
        folder = root / f"q235-{name}-01"
        current, = rows(folder/"summary.csv")
        if current["method"]!=name or current["matches_identity"]!="8192":
            raise ValueError("Review control outputs")
        groups.append([current])
    for group in groups:
        for row in group:
            if (int(row["commits"])<=0 or int(row["committed_pairs"])<=0 or row.get("migration_outcome","committed")!="committed" or row["staging_skips"]!="0"
                or row["committed_pairs"]!=row["issued_pairs"] or any(
                    row[k]!=primary[0][k] for k in ("model_revision","workload_sha256","input_len",
                    "output_len","ep","requests","staging_mib","concurrency","alignment"))):
                raise ValueError("Incomparable controls")
    return groups


def plot(root, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    groups = load(root)
    ink,muted,grid = "#142d43","#47647b","#dce7ef"
    palette=["#087f72","#b95b20","#4d5ba6"]
    fig=plt.figure(figsize=(13,7.3),facecolor="white")
    def label(x,y,value,size=10,weight="normal",color=ink):
        fig.text(x,y,value,color=color,fontsize=size,fontweight=weight)
    label(.055,.927,"Qwen3-235B-A22B-FP8    /    Scheduling and search budget",19,"bold")
    label(.055,.871,"Domain shift     •     EP8     •     8,192 requests     •     1,024 in / 1 out     •     Concurrency 128",11,color=muted)
    fig.legend([Patch(color=c) for c in palette],["Full AERO   (3 runs)","Fixed-16   (1 run)","Half budget   (1 run)"],
               loc="lower left",bbox_to_anchor=(.048,.78),frameon=False,ncol=3,labelcolor=ink)
    def values(group,key):
        return [float(row[key])/(1000 if key=="host_ms" else 1) for row in group]
    for j,(key,title) in enumerate([("requests_per_s","Throughput (requests/s)"),
                                  ("committed_pairs","Exchange pairs"),
                                  ("host_ms","Host time (s)")]):
        ax=fig.add_axes([.055+j*.318,.48,.255,.225])
        label(.055+j*.318,.732,title,12,"bold")
        data=[values(g,key) for g in groups]
        ax.set_xlim(0,max(max(g) for g in data)*1.29)
        for i,v in enumerate(data):
            m=median(v)
            ax.barh(2-i,m,color=palette[i],height=.54)
            if i==0:
                ax.scatter(v,[2.13,2,1.87],s=19,c=ink,edgecolors="white",linewidths=.7,zorder=3)
            ax.annotate(f"{m:,.0f}" if key=="committed_pairs" else f"{m:.2f}",
                        (max(v),2-i),xytext=(5,0),textcoords="offset points",va="center",color=ink,fontsize=10)
        ax.set_yticks([])
        ax.tick_params(colors=muted,labelsize=9,length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=grid)
    ax=fig.add_axes([.055,.175,.89,.20])
    ax.axis("off")
    cols=["sampled_forwards","searches","candidate_checks","commits","staging_skips","max_worst_ratio"]
    names=["Full AERO","Fixed-16","Half budget"]
    cells=[[n]+[" / ".join(f"{v:.3f}" if k=="max_worst_ratio" else f"{v:.0f}" for v in values(g,k))
                for k in cols] for n,g in zip(names,groups)]
    table=ax.table(cellText=cells,colLabels=["Method","Forwards sampled","Searches","Checks","Commits","Skips","Max. layer skew"],
                   colWidths=[.13,.16,.12,.18,.11,.10,.20],bbox=[0,0,1,1],cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#dff0ee" if i==0 else "#eef4f7" if i%2 else "#f8fafb")
        cell.set_text_props(color=ink,weight="bold" if not i or not j else "normal")
    label(.055,.104,"Bars show medians. Dots and slash-separated values show historical runs. The two new runs are nonconcurrent controls.",10,color=muted)
    label(.055,.061,"Host time sums EP0 staging and commit calls. Skew is the maximum observed padded peak-to-mean load ratio across layers and windows.",9.5,color=muted)
    fig.savefig(out,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--results",type=Path,default=Path("B300/results"))
    args=parser.parse_args()
    plot(args.results,args.out)
