"""EP8 correctness gate for the isolated AERO copy. Never a formal throughput run."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

if __package__:
    from . import modern, models, run, engine
else:
    import modern, models, run, engine

ARMS = ("identity", "repeat", "diagnostic", "aero")


def command(mid, model, port):
    args = modern.launch(model, mid, port, True)
    args += ["--attn-dp-size", "8", "--disable-shared-experts-fusion", "--chunked-prefill-size",
             "16384", "--ep-dispatch-algorithm", "static"]
    if mid == "glm53":
        args += ["--moe-runner-backend", "deep_gemm"]
    return args


def flags(arm, mid):
    return dict(modern.runtime_env(mid), SGLANG_OPT_DEEPGEMM_MEGA_GATE="0",
                B300_MODERN_AERO=str(int(arm in ("aero", "diagnostic"))),
                AERO_VERIFY_MIGRATION_BYTES=str(int(arm == "diagnostic")),
                NCCL_IB_DISABLE="1", NVSHMEM_REMOTE_TRANSPORT="none",
                NVSHMEM_IB_ENABLE_IBGDA="0")


def validate(folder, arm):
    path = folder/arm
    summary = run.read(path/"summary.json")
    if not (summary["valid"] and summary["probes_match"] and summary["completed"] == 2048
            and summary["output_len"] == 1 and summary["output_tokens"] == 2048):
        raise RuntimeError("Incomplete pilot or serial probe failure")
    def probes(src, stage):
        rows = [json.loads(line) for line in (src/f"probes_{stage}.jsonl").read_text().splitlines()]
        if len(rows) != 4:
            raise RuntimeError("Missing serial probes")
        return [(r["index"], r["input_sha256"], r["output_sha256"]) for r in rows]
    if not probes(path, "before") == probes(path, "after") == probes(folder/"identity", "before"):
        raise RuntimeError("Serial probes differ from the same-stack identity")
    server = path/"server.log"
    log = server.read_text(errors="replace")
    if "Decoder tail graph: captured" in log:
        raise RuntimeError("Unexpected decoder tail graph")
    if arm in ("identity", "repeat"):
        if "[AERO]" in log or "swap(s) done" in log:
            raise RuntimeError("Unexpected intervention in baseline")
        return
    audit = engine.audit(server, "aero")
    run.write(path/"audit.json", audit)
    # The inverse in a diagnostic can share a window with the first swap.
    # Count both raw issue/commit events on each rank instead of deduplicating by window.
    if (not audit["active"] or not audit["searches"] or audit["staging_skips"]
            or (arm != "diagnostic" and audit["migration_outcome"] != "committed")
            or log.count("modern weights verified") != 8):
        raise RuntimeError("Missing audited routes, planning or actual commits")
    for rank in range(8):
        rank_log = [line for line in log.splitlines() if re.search(rf" EP{rank} PID[0-9]+\]", line)]
        issues = [int(m[2]) for line in rank_log if (m := engine._ISSUE.search(line))]
        commits = [(int(m[1]), int(m[3])) for line in rank_log if (m := engine._COMMIT.search(line))]
        if (not commits or issues != [n for n, _ in commits] or sum(issues) != audit["committed_pairs"]
                or any(total != sum(issues[:i+1]) for i, (_, total) in enumerate(commits))):
            raise RuntimeError(f"Unconfirmed per-rank migration on EP{rank}")
    if arm == "diagnostic":
        payloads = re.findall(r"IPC byte audit passed: rank=(\d+) tensors=(\d+)", log)
        if (sorted(int(rank) for rank, _ in payloads) != sorted(list(range(8))*2)
                or sum(int(n) for _, n in payloads) != 16):
            raise RuntimeError("Missing weight or scale byte verification")
        for marker, n in (("post-commit physical routes verified", 8), ("original placement restored", 8),
                          ("published mapping audit passed", 16)):
            if log.count(marker) != n:
                raise RuntimeError(f"Missing diagnostic evidence: {marker}")
        before, after = [
            [int(n) for n in re.findall(rf"watched slots verified restored={flag} tensors=(\d+)", log)]
            for flag in (False, True)]
        if (len(before) != 8 or len(after) != 8 or sum(before) < 8
                or sum(after) != sum(before)+8):
            raise RuntimeError("Neighbor or restoration evidence missing")
        if audit["committed_pairs"] != 2:
            raise RuntimeError("Expected exactly one swap and its inverse")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--session", required=True)
    p.add_argument("--until", required=True)
    p.add_argument("--model-id", choices=modern.NEW, required=True)
    p.add_argument("--port", type=int, default=31083)
    p.add_argument("--arm", choices=ARMS, required=True)
    args = p.parse_args()
    arm, mid = args.arm, args.model_id
    root = args.root.resolve()
    if root == run.ROOT or run.ROOT in root.parents or not re.fullmatch(mid+r"-[a-z0-9_-]{1,48}", args.session):
        raise ValueError("Use private storage and a new model-prefixed session")
    if importlib.metadata.version("sglang") != "1.0.1":
        raise RuntimeError("Use the independent SGLang 1.0.1 venv")
    model = root/"models"/mid
    private = root/"private"
    source = root/"runtime/modern-aero"
    package = source/"sglang/srt"
    files = list((package/"managers/pb_oeplb").glob("*.py"))
    files += [package/f for f in ("model_executor/model_runner.py", "layers/moe/topk.py",
                                    "layers/moe/token_dispatcher/deepep.py")]
    if run.sha(package/"managers/pb_oeplb/modern.py") != run.sha(run.HERE/"modern_aero_hooks.py"):
        raise RuntimeError("Stale modern overlay")
    folder = private/args.session
    dest = folder/arm
    end = run.deadline(args.until)
    cmd = command(mid, model, args.port)
    os.umask(0o077)
    with (private/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if time.time() > end-7200 or (folder/"STOP").exists():
            raise RuntimeError("Insufficient remaining time or stop requested")
        manifest = dict(index=models.check_model(model, mid), argv=cmd, end=end,
                        sources={str(f.relative_to(package)):run.sha(f) for f in files},
                        driver=run.sha(Path(__file__)), client=run.sha(run.HERE/"client.py"))
        stream = folder/"switch.jsonl"
        if arm == "identity":
            folder.mkdir(exist_ok=False)
            run.event(folder, "preparing", trial=arm)
            with (folder/"metadata.json").open("w") as fp:
                subprocess.run([sys.executable, str(run.HERE/"workload.py"), "--model", str(model),
                                "--scenario", "switch", "--count", "2048", "--input-len", "1024",
                                "--output-len", "1", "--out", str(stream)], check=True, stdout=fp, timeout=600)
            run.write(folder/"manifest.json", dict(manifest, stream=run.sha(stream)))
        if (run.read(folder/"manifest.json") != dict(manifest, stream=run.sha(stream))
                or any(not (folder/a/"done.json").exists() for a in ARMS[:ARMS.index(arm)])):
            raise RuntimeError("Changed configuration or predecessor did not pass")
        dest.mkdir()
        env = flags(arm, mid)
        run.write(dest/"launch.json", dict(env=env, argv=cmd, arm=arm,
                  code_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip()))
        run.event(folder, "starting", trial=arm)
        url = f"http://127.0.0.1:{args.port}"
        with (dest/"server.log").open("wb") as fp:
            proc = subprocess.Popen(cmd, env=dict(os.environ, PYTHONPATH=str(source), **env),
                                    start_new_session=True, stdout=fp, stderr=subprocess.STDOUT)
            try:
                modern.ready(proc, url, model, min(end-2700, time.time()+2100), dest/"server.log")
                run.event(folder, "measuring", trial=arm)
                client = [sys.executable, str(run.HERE/"client.py"), "--requests", str(stream),
                          "--url", url, "--concurrency", "128", "--probes", "4", "--out", str(dest)]
                if arm != "identity":
                    client.extend(["--reference", str(folder/"identity")])
                with (dest/"client.log").open("w") as log:
                    subprocess.run(client, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   timeout=min(1200, max(1, end-2700-time.time())))
                if proc.poll() is not None:
                    raise RuntimeError("Server exited")
                validate(folder, arm)
                run.write(dest/"done.json", dict(arm=arm, scope="correctness_only"))
                run.event(folder, "done", trial=arm)
            except BaseException as exc:
                run.event(folder, "failed", trial=arm, error=type(exc).__name__)
                raise
            finally:
                run.stop(proc)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
