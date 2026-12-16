"""Print a local, per-block Markdown report from a completed stage."""
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def report(root):
    setup = load(root / "plan.json")
    summary = load(root / "summary.json")
    p = setup["profile"]
    print(f"# {setup['stage']} · {p['requests']} requests · "
          f"{p['input_len']} in / {p['output_len']} out · concurrency {p['concurrency']}\n")
    print("| Workload | Block | Method | Req/s | Output tok/s | Total s | TTFT ms (mean / P95) "
          "| TPOT ms (mean / P95) | AERO vs method |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    diagnostics = []
    for case in setup['cases']:
        w, b = case["workload"], case["block"]
        result = load(root / f"{w}-{b:02d}" / "comparison.json")
        for method in case['order']:
            t = result["trials"][method]
            gain = result["throughput_gain_pct"].get(method)
            pct = "—" if gain is None else f"{gain:+.2f}%"
            print(f"| {w} | {b} | {method} | {fmt(t['requests_per_s'])} | "
                  f"{fmt(t['output_tokens_per_s'])} | {fmt(t['duration_s'])} | "
                  f"{fmt(t['mean_ttft_ms'])} / {fmt(t['p95_ttft_ms'])} | "
                  f"{fmt(t['mean_tpot_ms'])} / {fmt(t['p95_tpot_ms'])} | {pct} |")
        info = result["trials"]["aero"]["events"]
        diff = [m for m, matched in result["stream_output_matches"].items() if not matched]
        diagnostics.append(f"- {w} #{b} · Triton M {info['block_sizes']} · "
                           f"{info['sampled']} sampled forwards · {info['searches']} searches · "
                           f"{info['planned']} planned pairs · {info['commits']} commits "
                           f"({info['committed_swaps']} pairs) · {info['staging_skips']} staging skips · "
                           f"pending at end {info['pending_at_end']} · states {info['states']}")
        if not info["commits"]:
            diagnostics.append("  - **No in-service AERO commit.** Retain this result separately.")
        if diff:
            diagnostics.append("  - **Check concurrent output differences** against " + ", ".join(diff))
    print("\n## Measurement checks\n")
    print("\n".join(diagnostics))
    print("\n## Mean paired throughput change\n")
    for workload, s in summary.items():
        gains = ", ".join(f"vs {m} {pct:+.2f}%" for m, pct in s["mean_paired_gain_pct"].items())
        print(f"- {workload} ({s['blocks']} blocks) · {gains}")
    print("\nThe smoke stage checks correctness only. A missing TPOT denotes one output token "
          "or merged first chunks. No method is excluded for a slowdown.")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
