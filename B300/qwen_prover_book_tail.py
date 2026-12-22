"""Recompute nearest-rank TTFT percentiles from the accepted drained Qwen session."""
import argparse
import math
from pathlib import Path
import statistics

if __package__:
    from . import export, qwen_prover_book_report as pb
else:
    import export
    import qwen_prover_book_report as pb


def summarize(folder, archived, *, concurrency=128):
    methods = {}
    reference = None
    for method in pb.METHODS:
        path = folder / "runs" / f"prefill-prover_book-01-{method}"
        record = export.read_run(path / "done.json")
        row, outputs, _ = record
        pb.verify_service(path, row, concurrency=concurrency)
        events = pb.timings(path, row)
        if reference is None:
            reference = (record, events)
        else:
            if (export.compare(record, reference[0])["matching_requests"] != 8192
                    or any(a[3] != b[3] for a, b in zip(events, reference[1]))):
                raise ValueError("Accepted input/output agreement failed")
        methods[method] = (row, events)
    import csv
    with (archived / "summary.csv").open() as fp:
        full = {r["method"]: r for r in csv.DictReader(fp)}
    with (archived / "segments.csv").open() as fp:
        segments = {(r["method"], r["domain"]): r for r in csv.DictReader(fp) if r["part"] == "all"}
    result = []
    for method, (row, events) in methods.items():
        if any(str(row[k]) != full[method][k] for k in
               ("concurrency", "code_sha", "workload_sha256", "model_revision")):
            raise ValueError("Archived setup differs from live records")
        for domain, start, end in (("full", 0, 8192), ("prover", 0, 4096), ("book", 4096, 8192)):
            values = sorted(r[2] for r in events[start:end])
            n = len(values)
            expected = full[method] if domain == "full" else segments[method, domain]
            percentiles = {f"p{p}_ttft_ms": values[math.ceil(p * n / 100) - 1] for p in (50,90,95,99)}
            average = statistics.mean(values)
            if (not math.isclose(average, float(expected["mean_ttft_ms"]), rel_tol=1e-10, abs_tol=1e-8)
                    or not math.isclose(percentiles["p95_ttft_ms"], float(expected["p95_ttft_ms"]),
                                        rel_tol=1e-10, abs_tol=1e-8)):
                raise ValueError(f"Archived mean/P95 differs for {method}/{domain}")
            result.append(dict(method=method, domain=domain, requests=n,
                               mean_ttft_ms=average, **percentiles,
                               p90_rank=math.ceil(90*n/100),
                               code_sha=row["code_sha"], workload_sha256=row["workload_sha256"]))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("archived",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--concurrency",type=int,default=128)
    args=parser.parse_args()
    rows=summarize(args.folder,args.archived,concurrency=args.concurrency)
    args.out.mkdir(parents=True,exist_ok=False)
    pb.save(args.out/"summary.csv",list(rows[0]),rows)
