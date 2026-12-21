"""Replay the original Qwen inputs with one drained domain boundary."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time

if __package__:
    from . import client, export, run, workload, qwen_prover_book_report as pb
else:
    import client, export, run, workload, qwen_prover_book_report as pb

ORIGINAL = "53293204bc5ffb931d9c0e550ab39200d328a466653ff927ad3ba988e113e61f"
REGROUPED = "0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40"
DOMAINS = ("prover", "book")


def freeze(src, dest, *, expected=ORIGINAL, count=8192, length=1024):
    """Only the position, phase and scenario may change. Never retokenize."""
    if run.sha(src) != src.with_suffix(".sha256").read_text().strip():
        raise ValueError("Original file checksum mismatch")
    jobs, spec = client.prepare(src)
    if (spec["scenario"], spec["count"], spec["input_len"], spec["output_len"],
            spec["workload_sha256"]) != ("switch", count, length, 1, expected):
        raise ValueError("Expected the archived four-segment workload")
    ordered = {d: [meta["input_sha256"] for meta, _ in jobs if meta["domain"] == d]
               for d in DOMAINS}
    del jobs
    if set(ordered["prover"]) & set(ordered["book"]):
        raise ValueError("Identical prompts in both domains")
    digest = workload.digest([[i, phase, d, ordered[d][i % (count//2)], 1]
                              for i, (phase,d) in enumerate(workload.scenario_order(pb.SCENARIO, count))])
    if expected == ORIGINAL and digest != REGROUPED:
        raise ValueError("Domain order differs from independently rebuilt stream")
    metadata = dict(spec, scenario=pb.SCENARIO, workload_sha256=digest,
                    source_workload_sha256=expected, source_file_sha256=run.sha(src),
                    unique_by_domain={d: len(set(v)) for d,v in ordered.items()},
                    requests_by_domain={d: len(v) for d,v in ordered.items()},
                    cross_domain_duplicates=0, drain_before_book=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    checksum, manifest = dest.with_suffix(".sha256"), dest.with_suffix(".metadata.json")
    if not dest.exists():
        if manifest.exists() or checksum.exists():
            raise FileExistsError("Incomplete existing stream, leave it intact")
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp)/dest.name
            with path.open("xb") as out:
                i = 0
                for phase, domain in enumerate(DOMAINS):
                    with src.open() as f:
                        for line in f:
                            r = json.loads(line)
                            if r["domain"] != domain:
                                continue
                            r.update(index=i, scenario=pb.SCENARIO, phase=phase)
                            out.write(workload.encode(r) + b"\n")
                            i += 1
            if client.prepare(path)[1]["workload_sha256"] != digest:
                raise ValueError("Wrong per-domain order")
            path.rename(dest)
            checksum.write_text(run.sha(dest))
            run.write(manifest, metadata)
    elif (run.read(manifest) != metadata or checksum.read_text() != run.sha(dest)
          or client.prepare(dest)[1]["workload_sha256"] != digest):
        raise ValueError("Changed stream, keep the previous session intact")
    return metadata


def trial(method):
    return run.Trial("prefill", 8, 8192, 1024, 1, 128, 1, pb.SCENARIO, method)


def launch(args):
    ref = args.root/"private/q235-prefill-01"
    source = ref/"inputs/switch-8192-1024-1.jsonl"
    base = run.read(ref/"manifest.json")
    if base["end"] != run.deadline(args.until):
        raise ValueError("Use the original allocation deadline")
    folder = args.root/"private"/args.session
    folder.mkdir(exist_ok=True)
    dest = folder/"inputs"/trial("identity").stream
    info = freeze(source, dest)
    run.event(folder, "stream_verified", **info)
    if args.prepare_only:
        return
    run.check_pilot(ref)
    args.model = Path(base["config"]["model"])
    args.model_id, args.baselines = "q235", "default"
    args.preflight = args.root/"private/q235.prefill.strict.json"
    os.environ["B300_STATIC_PROFILE"] = str(run.HERE/"profiles/logical_count_235b.json")
    manifest = run.session(args, folder)
    for k,v in base["config"].items():
        if k != "sources" and manifest["config"][k] != v:
            raise ValueError("Changed configuration " + k)
    identity = None
    for method in pb.METHODS[:pb.METHODS.index(args.through)+1]:
        job = trial(method)
        path = folder/"runs"/job.key
        done = path/"done.json"
        if not done.exists():
            if path.exists():
                raise FileExistsError(f"Inspect incomplete {job.key} before resuming")
            if manifest["end"] - time.time() < 8100:
                raise TimeoutError("Preserve the allocation closeout reserve")
            run.event(folder, "starting", trial=job.key)
            try:
                run.run_one(args, folder, job, manifest)
            except BaseException as exc:
                run.event(folder, "failed", trial=job.key, error=type(exc).__name__)
                raise
        record = export.read_run(done)
        row = record[0]
        if (row["method"] != method or row["workload_sha256"] != info["workload_sha256"]
                or row["code_sha"] != manifest["code_sha"]):
            raise ValueError("Results from a different workload or session")
        pb.verify_service(path, row)
        pb.timings(path, row)
        if method == "identity":
            identity = record
        matched = export.compare(record, identity)["matching_requests"]
        run.event(folder, "checked", trial=job.key, matched=matched, requests=8192,
                  drain_gap_ms=row["drain_gap_ms"], req_s=row["requests_per_s"])
        if matched != 8192:
            raise ValueError("Output mismatch, stop for diagnosis before the next method")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--until", required=True)
    p.add_argument("--port", type=int, default=31080)
    p.add_argument("--session", default="q235-prover-book-01")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--through", choices=pb.METHODS, default="eplb")
    args = p.parse_args()
    args.root = args.root.resolve()
    private = (args.root/"private").resolve()
    if (not re.fullmatch(r"q235-prover-book-[0-9]+", args.session)
            or run.ROOT == private or run.ROOT in private.parents
            or (private/args.session).resolve().parent != private):
        raise ValueError("Invalid private session")
    os.umask(0o077)
    with (private/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
