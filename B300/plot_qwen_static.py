"""Absolute Qwen throughput, with one-off static runs distinct from historical blocks."""
import argparse
import csv
from pathlib import Path
from statistics import median

METHODS = ("identity","aero","eplb","static","datafore","moetuner")
SCENARIOS = ("prover","book","switch")
NAMES = ("Identity","AERO","Dynamic EPLB","Static EPLB","DataFore-style","MoETuner-style¹")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(root):
    historical = root/"q235-prefill-01"
    raw = read(historical/"summary.csv")
    result = {}
    for s in SCENARIOS:
        for method in METHODS[:4]:
            rows = [r for r in raw if r["scenario"]==s and r["method"]==method and r["suite"]=="prefill"]
            if sorted(r["block"] for r in rows)!=["1","2","3"]:
                raise ValueError("Missing historical run")
            result[s,method] = rows
    for method in METHODS[4:]:
        hashes = set()
        for s in SCENARIOS:
            folder = root/f"q235-{method}-{s}-01"
            row, = read(folder/"summary.csv")
            if (row["method"]!=method or row["scenario"]!=s or int(row["commits"])
                    or float(row["requests_per_s"])<=0):
                raise ValueError("Invalid static record")
            hashes.add(row["mapping_sha256"])
            pairs = read(folder/"pairs.csv")
            matches = [int(r["matching_requests"]) for r in pairs if r["historical_control"]=="identity"]
            if len(matches)!=3 or len(set(matches))!=1 or matches[0]!=int(row["matches_identity"]):
                raise ValueError("Missing or inconsistent output checks")
            result[s,method] = [row]
        if len(hashes)!=1:
            raise ValueError("Changing static placement")
    keys = ("model_revision","index_sha256","model_backend","ep","workload_sha256",
            "requests","concurrency","input_len","output_len")
    for s in SCENARIOS:
        if len({tuple(row[k] for k in keys) for method in METHODS for row in result[s,method]})!=1:
            raise ValueError("Different workload or serving configuration")
    return result


def plot(root,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    rows=load(root)
    ink,muted,grid="#142d43","#47647b","#dce7ef"
    palette=["#8393ab","#087f72","#bd6024","#4d5ba6","#983f72","#16678b"]
    fig=plt.figure(figsize=(13.4,6.8),facecolor="white")
    def label(x,y,value,size=10,weight="normal",color=ink):
        fig.text(x,y,value,color=color,fontsize=size,fontweight=weight)
    label(.055,.92,"Qwen3-235B-A22B-FP8    /    Placement controls",20,"bold")
    label(.055,.861,"Throughput in requests/s    •    EP8    •    8,192 requests    •    1,024 in / 1 out    •    Concurrency 128",11,color=muted)
    fig.legend(handles=[
        Line2D([0],[0],marker="o",lw=1.8,color=ink,label="Historical median and range of 3 blocks"),
        Line2D([0],[0],marker="D",lw=0,color=ink,label="Single later run with an independent code profile")],
        ncol=2,frameon=False,loc="lower left",bbox_to_anchor=(.048,.768),labelcolor=ink)
    rates=[float(row["requests_per_s"]) for group in rows.values() for row in group]
    for j,(scenario,title) in enumerate(zip(SCENARIOS,("Prover","BookCorpus","Domain shift"))):
        ax=fig.add_axes([.179+.271*j,.268,.236,.414])
        label(.179+.271*j,.704,title,12,"bold")
        ax.set_ylim(5.6,-.6)
        ax.set_xlim(min(rates)-.8,max(rates)+2.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=grid)
        ax.axhline(3.5,lw=1,ls="--",color="#adbac8")
        ax.set_yticks(range(6),NAMES if j==0 else [""]*6)
        ax.tick_params(axis="y",length=0,pad=12,labelcolor=ink,labelsize=10.5)
        ax.tick_params(axis="x",length=0,pad=7,labelcolor=muted,labelsize=9)
        ax.spines[:].set_visible(False)
        for i,m in enumerate(METHODS):
            group=[float(r["requests_per_s"]) for r in rows[scenario,m]]
            center=median(group)
            ax.plot([min(group),max(group)],[i,i],lw=2.5,color=palette[i])
            ax.scatter(center,i,marker="o" if i<4 else "D",s=52,c=palette[i],zorder=3)
            ax.annotate(f"{center:.2f}",(max(group),i),xytext=(9,0),textcoords="offset points",
                        color=ink,va="center",fontsize=10)
    label(.055,.144,"¹ MoETuner-style uses a min-max ILP. Both new methods assign 16 experts per GPU without replicas. Each EPLB control adds 16 replicas per layer.",9.6,color=muted)
    label(.055,.097,"The single runs are nonconcurrent comparisons. The original static EPLB profile has unverified independence.",9.6,color=muted)
    scores=[int(rows[s,m][0]["matches_identity"]) for s in SCENARIOS for m in METHODS[4:]]
    label(.055,.05,f"Single-token matches against Identity across the six new runs: {sum(scores):,} / {6*8192:,}.",9.6,color=muted)
    fig.savefig(path,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--results",type=Path,default=Path("B300/results"))
    args=p.parse_args()
    plot(args.results,args.out)
