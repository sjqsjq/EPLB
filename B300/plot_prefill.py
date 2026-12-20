"""Plot a single complete q235 prefill block from its sanitized export."""
import argparse
import csv
import math
from pathlib import Path

if __package__:
    from .export import GROUP
else:
    from export import GROUP

SCENARIOS = ("prover", "book", "switch")
METHODS = ("identity", "aero", "eplb", "static")
LABELS = ("Identity", "AERO", "Dynamic EPLB", "Static EPLB")
COLORS = ("#8392a6", "#00776c", "#bd5b25", "#5361a2")


def load_block(path, block):
    with (path/"summary.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["suite"] == "prefill" and int(r["block"]) == block]
    by_key = {(r["scenario"], r["method"]): r for r in rows}
    if len(rows) != 12 or set(by_key) != {(s, m) for s in SCENARIOS for m in METHODS}:
        raise ValueError("Need all four methods in all three scenarios exactly once")
    if len({(r["model_revision"], r["code_sha"], r["index_sha256"]) for r in rows}) != 1:
        raise ValueError("Mixed software or weights")
    for s in SCENARIOS:
        group = [by_key[s, m] for m in METHODS]
        if len({tuple(r[k] for k in GROUP) for r in group}) != 1:
            raise ValueError("Pairing conditions differ")
        for r in group:
            if (r["model_id"], r["ep"], r["input_len"], r["output_len"], r["requests"],
                    r["concurrency"]) != ("q235", "8", "1024", "1", "8192", "128"):
                raise ValueError("Unexpected prefill workload")
            if not all(math.isfinite(float(r[k])) and float(r[k]) > 0
                       for k in ("requests_per_s", "p95_ttft_ms")):
                raise ValueError("Missing or invalid service metric")
    return by_key


def plot(path, block, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    data = load_block(path, block)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#18283b",
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.axisbelow": True, "axes.titleweight": "bold",
                         "xtick.color": "#253747", "ytick.color": "#56697a", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(13.5, 7.6), facecolor="white")
    fig.text(.052, .93, "Qwen3-235B-A22B-FP8   /   Prefill service", size=21, weight="bold")
    fig.text(.052, .88, f"Block {block} preview    •    EP8    •    8,192 requests per run    •    "
             "1,024 input tokens, 1 output token    •    Concurrency 128", color="#486073", size=12)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, LABELS)],
               loc="upper left", bbox_to_anchor=(.045, .855), frameon=False, ncol=4, fontsize=11)
    names = ("Prover", "BookCorpus", "Domain shift")
    for i, metric in enumerate(("requests_per_s", "p95_ttft_ms")):
        ax = fig.add_axes([.06 + .495*i, .438, .418, .29])
        ax.set_title(("Throughput vs. Identity (%)", "P95 time to first token (s)")[i],
                     loc="left", fontsize=13, pad=16)
        ax.grid(axis="y", color="#e3e8ed")
        ax.axhline(0, color="#8190a0", lw=.8)
        methods = METHODS[1:] if i == 0 else METHODS
        width = .8 / len(methods)
        values = []
        for j, m in enumerate(methods):
            x = [k + width*(j-(len(methods)-1)/2) for k in range(3)]
            v = [float(data[s, m][metric]) for s in SCENARIOS]
            if not i:
                v = [100*(a/float(data[s, "identity"][metric])-1) for a, s in zip(v, SCENARIOS)]
            else:
                v = [a/1000 for a in v]
            values.extend(v)
            bars = ax.bar(x, v, color=COLORS[METHODS.index(m)], width=width*.86)
            ax.bar_label(bars, fmt="%.2f" if i else "%+.2f", fontsize=8, padding=3)
        extent = max(abs(a) for a in values) or 1
        ax.set_ylim(min(0, min(values)-.2*extent), max(0, max(values)+.2*extent))
        ax.set_xticks(range(3), names)
        ax.tick_params(length=0, pad=6)
    fig.text(.056, .329, "AERO migration audit", size=13, weight="bold")
    columns = ("Workload", "Commits", "Swap pairs", "Staging skips", "Host time (ms)", "QUIET / windows")
    table = []
    for name, s in zip(names, SCENARIOS):
        a = data[s, "aero"]
        table.append([name, a["commits"], f"{int(a['committed_pairs']):,}", a["staging_skips"],
                      f"{float(a['host_ms']):,.1f}", a["QUIET"]+" / "+a["windows"]])
    ax = fig.add_axes([.05, .111, .9, .19])
    ax.axis("off")
    tab = ax.table(cellText=table, colLabels=columns, cellLoc="center", bbox=(0, 0, 1, 1))
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.5)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e4f2f0" if not row else ("#f1f5f8" if row%2 else "#fbfcfd"))
        if not row:
            cell.set_text_props(weight="bold", color="#075f58")
    fig.text(.052, .054, "Host time sums staging and commit calls on EP0. It does not measure request blocking. "
             "One block cannot establish repeatability.", size=10, color="#486073")
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    plot(a.results, a.block, a.out)
