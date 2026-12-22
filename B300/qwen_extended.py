"""Run the authorized one-day extension on the archived, drained two-domain stream."""
import argparse
from dataclasses import replace
from datetime import datetime
import fcntl
import os
import re
from pathlib import Path
import shutil
import signal
import sys
import time

if __package__:
    from . import qwen_prover_book as original
else:
    import qwen_prover_book as original

run, pb, export = original.run, original.pb, original.export
OLD_END = datetime.fromisoformat("2026-12-22T03:08:21+00:00").timestamp()
MAX_END = OLD_END + 24 * 3600
LEVELS = (256, 512, 64)


def check_extension(args, base, archived):
    if not args.confirmed:
        raise ValueError("Confirm the extension and exclusive use of the original node")
    if base["end"] != OLD_END or archived["end"] != OLD_END:
        raise ValueError("Unexpected original allocation deadline")
    end = run.deadline(args.until)
    if not OLD_END < end <= MAX_END:
        raise ValueError("Use the approved extension deadline, at most 24 additional hours")
    return end


def copy_stream(archive, folder):
    """Validate and copy only the accepted Prover/BookCorpus stream, never the old switch."""
    name = original.trial("identity").stream
    src = archive/"inputs"/name
    expected = src.with_suffix(".sha256").read_text().strip()
    if run.sha(src) != expected:
        raise ValueError("Archived file checksum mismatch")
    dest = folder/"inputs"/name
    if not dest.parent.exists():
        # Publish the entire input directory only once, after all copies are complete.
        import tempfile
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp)/"inputs"
            temp.mkdir()
            for ext in (".jsonl", ".sha256", ".metadata.json"):
                shutil.copyfile(src.with_suffix(ext), temp/src.with_suffix(ext).name)
            temp.rename(dest.parent)
    if (dest.parent.is_symlink() or run.sha(dest) != expected
            or dest.with_suffix(".sha256").read_text().strip() != expected):
        raise ValueError("Changed private stream, do not overwrite it")
    _, spec = original.client.prepare(dest)
    if (spec["scenario"], spec["count"], spec["input_len"], spec["output_len"],
            spec["workload_sha256"]) != (pb.SCENARIO, 8192, 1024, 1, original.REGROUPED):
        raise ValueError("Expected the frozen 4096 Prover then 4096 BookCorpus input")


def run_group(args, folder, concurrency, end, base):
    copy_stream(args.root/"private/q235-prover-book-01", folder)
    run.event(folder, "stream_verified", concurrency=concurrency,
              workload_sha256=original.REGROUPED, end=end)
    if args.prepare_only:
        return
    manifest = run.session(args, folder)
    if manifest["end"] != end:
        raise ValueError("Extension deadline mismatch")
    for key, value in base["config"].items():
        if key != "sources" and manifest["config"][key] != value:
            raise ValueError("Changed configuration " + key)
    for method in pb.METHODS[:pb.METHODS.index(args.through)+1]:
        job = replace(original.trial(method), concurrency=concurrency)
        path = folder/"runs"/job.key
        done = path/"done.json"
        if not done.is_file():
            if path.exists():
                raise FileExistsError(f"Inspect incomplete {job.key} before resuming")
            if end - time.time() < 8100 or (folder/"STOP").exists():
                raise InterruptedError("Preserve closeout reserve or operator stop")
            run.event(folder, "starting", trial=job.key, concurrency=concurrency)
            run.run_one(args, folder, job, manifest)
        record = export.read_run(done)
        row = record[0]
        if (row["method"] != method or row["workload_sha256"] != original.REGROUPED
                or row["code_sha"] != manifest["code_sha"]):
            raise ValueError("Results from a different workload or session")
        pb.verify_service(path, row, concurrency=concurrency)
        pb.timings(path, row)
        if method == "identity":
            identity = record
        matched = export.compare(record, identity)["matching_requests"]
        run.event(folder, "checked", trial=job.key, concurrency=concurrency,
                  matched=matched, requests=8192, drain_gap_ms=row["drain_gap_ms"],
                  req_s=row["requests_per_s"])
        if matched != 8192:
            raise ValueError("Output mismatch, stop this group for diagnosis")
    if args.through == pb.METHODS[-1] and not (folder/"report").exists():
        pb.report(folder, folder/"report", concurrency=concurrency)


def launch(args):
    private = (args.root/"private").resolve()
    if run.ROOT == private or run.ROOT in private.parents:
        raise ValueError("Choose private storage outside the repository")
    ref = private/"q235-prefill-01"
    base = run.read(ref/"manifest.json")
    end = check_extension(args, base, run.read(private/"q235-prover-book-01/manifest.json"))
    if len(set(args.concurrency)) != len(args.concurrency) or not set(args.concurrency) <= set(LEVELS):
        raise ValueError("Choose distinct new concurrency levels")
    args.model = Path(base["config"]["model"])
    args.model_id, args.baselines = "q235", "default"
    args.preflight = private/"q235.prefill.strict.json"
    os.environ["B300_STATIC_PROFILE"] = str(run.HERE/"profiles/logical_count_235b.json")
    with (private/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.check_pilot(ref)
        failures = []
        for c in args.concurrency:
            suffix=getattr(args,"session_suffix", "")
            folder = private/f"q235-prover-book-{c}{suffix}"
            if folder.is_symlink() or folder.resolve().parent != private:
                raise ValueError("Invalid extension session")
            folder.mkdir(exist_ok=True)
            try:
                run_group(args, folder, c, end, base)
            except InterruptedError:
                run.event(folder, "paused", concurrency=c)
                raise
            except Exception as exc:
                run.event(folder, "failed", concurrency=c, error=type(exc).__name__)
                print(f"C{c} incomplete: {exc}", file=sys.stderr, flush=True)
                failures.append(c)
        if failures:
            raise RuntimeError(f"Inspect failed groups: {failures}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--until", required=True, help="Confirmed platform end with UTC offset")
    p.add_argument("--confirmed", action="store_true", required=True,
                   help="Extension and exclusive use of the original node verified")
    p.add_argument("--port", type=int, default=31080)
    p.add_argument("--concurrency", nargs="+", type=int, choices=LEVELS, default=LEVELS)
    p.add_argument("--through", choices=pb.METHODS, default=pb.METHODS[-1])
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--session-suffix", default="", help="Append -retry-N for a separate complete retry")
    args = p.parse_args()
    args.root = args.root.resolve()
    if args.session_suffix and not re.fullmatch(r"-retry-[0-9]+",args.session_suffix):
        p.error("session suffix must be -retry-N")
    os.umask(0o077)
    launch(args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
