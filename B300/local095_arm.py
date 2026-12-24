"""Run one Q235 LOCAL-095 arm under the existing two-lock supervisor.

'run' and 'report' never publish logs. Pass only new aggregate reports to git.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import client
import engine
import export
import run
from qwen_local083_modes import setup, save
from qwen_local087_window_audit import kv_tokens
from qwen_local090_controls import phases, KV

NATIVE = ("identity", "repeat")
ARMS = NATIVE + ("quiet_full", "recover_regular")
END = datetime(2026, 12, 26, 3, 8, 21, tzinfo=timezone.utc).timestamp()
REFERENCE = run.HERE / "results/q235-local084-prover_book-aero-32/summary.csv"
RESERVE = 900


def label(arm):
    return "q235-local095-" + arm + "-01"


def job_for(arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    return run.Trial("main", 8, 8192, 1024, 32, 128, 1, "prover_book",
                     arm if arm in NATIVE else "aero")


def guard(work, end):
    if not time.time() + RESERVE + 900 <= end <= END:
        raise ValueError("Check the renewed allocation and release reserve")
    if (work/"STOP").exists() or shutil.disk_usage(work).free < 2 * 1024**3:
        raise RuntimeError("STOP present or less than 2 GiB on private output volume")


def reference():
    with REFERENCE.open() as src:
        ref, = csv.DictReader(src)
    return ref


def check_input(a, job, base):
    src = a.private / "q235-local084-controls-inputs" / job.stream
    if run.sha(src) != src.with_suffix(".sha256").read_text().strip():
        raise ValueError("Frozen stream changed")
    _, meta = client.prepare(src)
    ref = reference()
    index = base["config"]["index"]
    if (meta["workload_sha256"], index["revision"], index["index_sha256"]) != (
            ref["workload_sha256"], ref["model_revision"], ref["index_sha256"]):
        raise ValueError("Different ordered input or model")
    return src, meta


def execute(a):
    end = run.deadline(a.until)
    guard(a.work, end)
    arm, root = a.arm, a.work / label(a.arm)
    if root.exists():
        raise FileExistsError("Existing attempt retained. Inspect it before any retry.")
    job = job_for(arm)
    strict, package, base, a.model = setup(a.private)
    src, meta = check_input(a, job, base)
    base_sha = strict["source_sha256"]
    if arm not in NATIVE:
        from local095_diagnostics import verified_runtime
        strict, package = verified_runtime(a.runtime, arm)
        if strict["model"] != run.read(a.private/"q235.route-production.strict.json")["model"]:
            raise ValueError("Diagnostic runtime pinned to a different model")
    command = run.command

    def build(trial, model, port):
        kind, argv, env = command(trial, model, port)
        argv.extend(("--max-total-tokens", str(KV)))
        if arm not in NATIVE:
            env.update(AERO_REGULAR_WINDOW="64", AERO_RECOVERY_WINDOW="8",
                       AERO_EXPERIMENT_VARIANT="")
        return kind, argv, env

    sha = subprocess.check_output(["git", "-C", str(run.ROOT), "rev-parse", "HEAD"], text=True).strip()
    meta_run = dict(created=run.utc(), end=end, code_sha=sha, config=base["config"],
                    runtime_code_sha=base["code_sha"], strict_source_sha256=strict["source_sha256"],
                    base_strict_source_sha256=base_sha, arm=arm, mode=arm,
                    workload_sha256=meta["workload_sha256"], driver_sha256=run.sha(Path(__file__)),
                    client_sha256=run.sha(run.HERE/"client.py"), private_prefix_lengths=[1,8,16])
    os.environ.update(PYTHONPATH=str(package.parent), PYTHONDONTWRITEBYTECODE="1",
                      AERO_PRIVATE_PREFIX_DIGESTS="1", AERO_PREPARE_INDICES="1",
                      AERO_REUSE_IPC="1", AERO_VERIFY_MIGRATION_BYTES="0", AERO_IPC_CACHE_ROUND="1",
                      AERO_FORWARD_EVENT="0", AERO_PREBUILD_IPC="0", AERO_PROFILE_MIGRATION="1",
                      AERO_FIRST_WAVE_TRACE="0", AERO_WINDOW_PHASE_TRACE="0", AERO_LATE_ROUTE_PREPARE_ROWS="8")
    guard(a.work, end)
    root.mkdir(mode=0o700)
    (root/"inputs").mkdir()
    for suffix in (".jsonl", ".metadata.json"):
        p = src.with_suffix(suffix).resolve(strict=True)
        (root/"inputs"/src.with_suffix(suffix).name).symlink_to(p)
    (root/"inputs"/src.with_suffix(".sha256").name).write_text(run.sha(src))
    run.write(root/"manifest.json", meta_run)
    a.archive_reserve_seconds = RESERVE
    run.command = build
    try:
        run.event(root, "starting", trial=job.key, mode=arm)
        run.run_one(a, root, job, meta_run)
    except BaseException as exc:
        run.event(root, "failed", trial=job.key, error=type(exc).__name__)
        raise
    finally:
        run.command = command


def read_arm(work, arm, runtime):
    root = work / label(arm)
    job = job_for(arm)
    dest = root/"runs"/job.key
    row, hashes, _ = export.read_run(dest/"done.json")
    manifest = run.read(root/"manifest.json")
    expected = reference()
    fields = export.MODEL + ("suite", "ep", "scenario", "block", "requests", "concurrency",
                             "input_len", "output_len", "workload_sha256", "probes")
    if any(str(row[k]) != expected[k] for k in fields) or kv_tokens(dest) != KV:
        raise ValueError("Wrong model, inputs, geometry or actual capacity")
    if row["method"] != job.method or row["code_sha"] != manifest["code_sha"] or manifest["arm"] != arm:
        raise ValueError("Wrong method or manifest")
    audit = engine.audit(dest/"server.log", "identity" if arm in NATIVE else "aero")
    if not audit["active"] or any(row[key] != audit[key] for key in export.CHECKS):
        raise ValueError("Backend recheck failed")
    if arm not in NATIVE:
        from local095_diagnostics import verify_log
        from qwen_extra_report import audit_ranks
        verify_log(runtime, arm, dest/"server.log", regular=64, recovery=8)
        audit_ranks(dest/"server.log", row)
    phase_rows, _ = phases(dest, row, arm)
    return dest, row, hashes, phase_rows


def prefix_agreement(left, right):
    def prefixes(result):
        dest, row, hashes, _ = result
        with (dest/"requests.jsonl").open() as fp:
            items = [json.loads(line) for line in fp]
        if len(items) != len(hashes) or len(items) != row["requests"]:
            raise ValueError("Incomplete request evidence")
        return [tuple(export.sha(v["output_prefix_sha256"][str(k)]) for k in (1, 8, 16))
                + (hashes[i],) for i, v in enumerate(items)]
    a, b = prefixes(left), prefixes(right)
    if not a or len(a) != len(b) or left[1]["workload_sha256"] != right[1]["workload_sha256"]:
        raise ValueError("Different paired streams")
    rows = []
    for domain, first, last in (("all", 0, len(a)), ("prover", 0, len(a)//2), ("book", len(a)//2, len(a))):
        matches = [[x == y for x, y in zip(j, k)] for j,k in zip(a[first:last], b[first:last])]
        if any(m != sorted(m, reverse=True) for m in matches):
            raise ValueError("Inconsistent nested output prefixes")
        for k, counts in zip((1, 8, 16, 32), zip(*matches)):
            rows.append(dict(domain=domain, first_tokens=k, requests=len(counts),
                             matching=sum(counts), agreement_pct=100*sum(counts)/len(counts)))
    return rows


def report(a):
    result = read_arm(a.work, a.arm, a.runtime)
    dest, row, _, phases_out = result
    pair_rows = []
    if a.arm != "identity" and (a.work/label("identity")/"runs"/job_for("identity").key/"done.json").exists():
        pair_rows = prefix_agreement(read_arm(a.work, "identity", a.runtime), result)
    windows = [] if a.arm in NATIVE else [dict(zip(export.WINDOW_FIELDS, w)) for w in export.window_rows(dest,row)]
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out/"summary.csv", [dict(row, arm=a.arm, kv_tokens=KV)])
    save(a.out/"phases.csv", phases_out)
    save(a.out/"windows.csv", windows)
    save(a.out/"vs_identity_prefixes.csv", pair_rows)
    (a.out/"provenance.md").write_text(
        f"LOCAL-095 {a.arm}. One fresh Q235 service, EP8 C128 KV{KV}, drained Prover then BookCorpus. "
        "New arms compute private output prefix digests in the client. Older controls only have full hashes. "
        "Prefix match is exact token-sequence agreement, not task accuracy. "
        "quiet_full and recover_regular are isolated sensitivity diagnostics, not default policies.\n")
    print(json.dumps({k:row[k] for k in ("requests_per_s", "mean_ttft_ms", "mean_tpot_ms", "commits")}))


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "report"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--runtime", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--port", type=int, default=31080)
    p.add_argument("--until")
    a = p.parse_args()
    if not a.runtime:
        a.runtime = a.work/"local095-runtime"
    if a.action == "run" and not a.until or a.action == "report" and not a.out:
        p.error("Supply --until for run or --out for report")
    (execute if a.action == "run" else report)(a)
