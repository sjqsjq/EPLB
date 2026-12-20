"""Plot every completed Qwen prefill block with raw points and paired medians."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

if __package__:
    from .plot_prefill import COLORS, GROUP, LABELS, METHODS, SCENARIOS, load_block
else:
    from plot_prefill import COLORS, GROUP, LABELS, METHODS, SCENARIOS, load_block


def load(path):
    with (path / "summary.csv").open() as f:
        ids = sorted({int(r["block"]) for r in csv.DictReader(f) if r["suite"] == "prefill"})
    if ids not in ([1, 2], [1, 2, 3]):
        raise ValueError("Require two or three consecutive full blocks")
    blocks = [load_block(path, i) for i in ids]
    with (path / "pairs.csv").open() as f:
        pairs = [r for r in csv.DictReader(f) if r["suite"] == "prefill" and r["baseline"] == "identity"]
    if len(pairs) != 9 * len(ids):
        raise ValueError("Missing or extra comparisons against Identity")
    for s in SCENARIOS:
        if len({tuple(b[s, "aero"][k] for k in GROUP if k != "block") for b in blocks}) != 1:
            raise ValueError("Workload or configuration changed between blocks")
        for i, block in zip(ids, blocks):
            for m in METHODS[1:]:
                row = block[s, m]
                (pair,) = [r for r in pairs if all(r[k] == row[k] for k in (*GROUP, "method"))]
                if int(pair["matching_requests"]) != int(row["requests"]) or not math.isclose(
                    float(pair["throughput_gain_pct"]), gain(block, s, m), abs_tol=1e-6
                ):
                    raise ValueError(f"Check outputs or pairing on block {i}, {s}, {m}")
    return blocks


def gain(block, scenario, method):
    return 100 * (
        float(block[scenario, method]["requests_per_s"])
        / float(block[scenario, "identity"]["requests_per_s"])
        - 1
    )


def plot(path, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    data = load(path)
    n = len(data)
    ink = "#172d40"
    muted = "#466378"
    names = ("Prover", "BookCorpus", "Domain shift")
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "text.color": ink,
            "axes.axisbelow": True,
            "axes.edgecolor": "none",
            "xtick.color": muted,
            "ytick.color": ink,
        }
    ):
        fig = plt.figure(figsize=(14.2, 9.3))
        fig.text(0.047, 0.935, "Qwen3-235B-A22B-FP8   /   Prefill service", fontsize=21, weight="bold")
        fig.text(
            0.047,
            0.89,
            f"{n} paired blocks    •    EP8    •    8,192 requests per run    •    "
            "1,024 input tokens, 1 output token    •    Concurrency 128",
            color=muted,
            fontsize=12,
        )
        fig.legend(
            handles=[Patch(color=c, label=l) for c, l in zip(COLORS, LABELS)],
            loc="upper left",
            bbox_to_anchor=(0.04, 0.866),
            frameon=False,
            ncol=4,
            fontsize=11,
        )
        fig.text(0.945, 0.831, "Dots show blocks. Bars show medians.", ha="right", color=muted)
        for column in range(2):
            ax = fig.add_axes([0.114 + 0.484 * column, 0.425, 0.344, 0.32])
            ax.set_title(
                ("Throughput vs. Identity (%)", "P95 time to first token (s)")[column],
                loc="left",
                weight="bold",
                fontsize=13,
                pad=15,
            )
            ax.grid(axis="x", color="#dce6ea")
            ax.axvline(0, lw=1, color=muted, zorder=2)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.tick_params(length=0, pad=8)
            ax.set_yticks([0, 1, 2], names)
            ax.set_ylim(2.51, -0.51)
            for y in (0.5, 1.5):
                ax.axhline(y, color="#dce6ea", lw=0.7)
            for i, s in enumerate(SCENARIOS):
                for j, m in enumerate(METHODS):
                    if not column and j == 0:
                        continue
                    y = i + (j - 1.5 if column else j - 2) * (0.212 if column else 0.27)
                    series = [
                        float(b[s, m]["p95_ttft_ms"]) / 1000 if column else gain(b, s, m) for b in data
                    ]
                    med = median(series)
                    ax.barh(y, med, color=COLORS[j], height=0.158 if column else 0.197, alpha=0.90)
                    for k, x in enumerate(series):
                        ax.plot(
                            x, y + 0.046 * (k - (n - 1) / 2), "o", color=ink, mec="white", mew=0.7, ms=4.7
                        )
                    label = f"{med:.2f}" if column else f"{med:+.2f}"
                    ax.annotate(
                        label,
                        (max(series) if med >= 0 else min(series), y),
                        xytext=(7 if med >= 0 else -7, 0),
                        textcoords="offset points",
                        ha="left" if med >= 0 else "right",
                        va="center",
                        weight="bold",
                        fontsize=9,
                    )
            lo, hi = ax.get_xlim()
            ax.set_xlim(0 if column else lo - 0.15 * (hi - lo), hi + 0.14 * (hi - lo))
        fig.text(0.05, 0.335, "AERO migration audit by block", fontsize=13, weight="bold")
        table = []
        for name, s in zip(names, SCENARIOS):
            rows = [b[s, "aero"] for b in data]

            def values(k):
                return "  /  ".join(str(int(r[k])) for r in rows)

            table.append(
                [
                    name,
                    values("commits"),
                    values("committed_pairs"),
                    values("staging_skips"),
                    "  /  ".join(f"{float(r['host_ms'])/1000:.2f}" for r in rows),
                    "  /  ".join(f"{r['QUIET']} of {r['windows']}" for r in rows),
                ]
            )
        ax = fig.add_axes([0.047, 0.122, 0.895, 0.186])
        ax.axis("off")
        tab = ax.table(
            cellText=table,
            colLabels=[
                "Workload",
                "Commits",
                "Swap pairs",
                "Staging skips",
                "Host time (s)",
                "QUIET windows",
            ],
            colWidths=[0.127, 0.11, 0.18, 0.13, 0.17, 0.283],
            cellLoc="center",
            bbox=(0, 0, 1, 1),
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(10)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#dff0ee" if not r else ("#f0f4f7" if r % 2 else "#fafbfc"))
            if not r:
                cell.set_text_props(weight="bold", color="#005d55")
        fig.text(
            0.048,
            0.076,
            "All one-token output hashes matched the paired Identity. "
            "Throughput changes use the Identity in the same block.",
            color=muted,
        )
        fig.text(
            0.048,
            0.048,
            "Host time sums EP0 staging and commit calls. It does not measure request blocking. "
            "Static profile independence remains unverified.",
            color=muted,
        )
        fig.savefig(destination, dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.results, args.out)
