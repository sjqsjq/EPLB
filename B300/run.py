"""Plan or resume matched B300 trials. Only 'run' starts GPU services."""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

if __package__:
    from . import engine, preflight
else:
    import engine, preflight

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ("identity", "aero", "eplb", "static")
ALL = ("prover", "book", "switch")
# Per block: each arm is one independent, freshly loaded service.
# Pilot is for validation only. A repeated Identity measures output variability.
SUITES = {
    "pilot": (8, 2048, 1024, 1, 128, 1, ("switch",), ("identity", "repeat", "aero", "eplb", "static")),
    "prefill": (8, 8192, 1024, 1, 128, 3, ALL, BASE),
    "main": (8, 4096, 1024, 32, 128, 3, ALL, BASE),
    "scale": (4, 4096, 1024, 32, 128, 2, ("switch",), BASE),
    "policy": (8, 4096, 1024, 32, 128, 2, ("switch",),
               ("identity", "aero", "fixed16", "fixed32", "fixed64", "all16", "immediate16")),
    "long": (8, 1024, 1024, 256, 128, 2, ("switch",), BASE),
}
VARIANTS = {"fixed16", "fixed32", "fixed64", "all16", "immediate16"}


@dataclasses.dataclass(frozen=True)
class Trial:
    suite: str
    ep: int
    count: int
    input_len: int
    output_len: int
    concurrency: int
    block: int
    scenario: str
    method: str
    model_id: str = "q235"

    @property
    def key(self):
        return f"{self.suite}-{self.scenario}-{self.block:02d}-{self.method}"

    @property
    def stream(self):
        return f"{self.scenario}-{self.count}-{self.input_len}-{self.output_len}.jsonl"


def available(model_id):
    if model_id not in ("q235", "v3"):
        raise ValueError("Use modern.py for v41flash and glm53")
    return list(SUITES) if model_id == "q235" else ["pilot", "main", "long"]


def trials(suites, model_id="q235", through_block=None, baselines="default"):
    if through_block is not None and through_block < 1:
        raise ValueError("Block numbering starts at 1")
    for name in suites:
        if name not in available(model_id):
            raise ValueError(f"Unsupported suite {name} for {model_id}")
        ep, n, i, o, c, repetitions, scenarios, methods = SUITES[name]
        if model_id == "v3" and name == "main":
            scenarios = ("prover", "switch")
        if model_id != "q235" or baselines != "default":
            methods = tuple(m for m in methods if m != "static")
        if baselines == "identity":
            methods = tuple(m for m in methods if m != "eplb")
        if through_block is not None:
            repetitions = min(through_block, repetitions)
        for block in range(repetitions):
            for j, scenario in enumerate(scenarios):
                offset = (block + j) % len(methods)
                order = methods[offset:] + methods[:offset]
                for method in order:
                    yield Trial(name, ep, n, i, o, c, block+1, scenario, method, model_id)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def event(folder, action, **values):
    data = dict(time=utc(), action=action, **values)
    with (folder / "progress.jsonl").open("a") as f:
        print(json.dumps(data), file=f)
    write(folder / "status.json", data)
    print(json.dumps(data), flush=True)


def deadline(value):
    until = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if until.tzinfo is None:
        raise ValueError("Include UTC offset or Z in --until")
    end = until.timestamp()
    if not 0 < end - time.time() <= 48*3600:
        raise ValueError("Supply the actual allocation end within the next 48 hours")
    return end


def command(job, model, port):
    kind = "aero" if job.method in VARIANTS else "identity" if job.method == "repeat" else job.method
    cmd, overrides = engine.build(str(model), kind, job.ep, port, job.model_id)
    overrides["AERO_EXPERIMENT_VARIANT"] = job.method if job.method in VARIANTS else ""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = visible.split(",") if visible else list(map(str, range(8)))
    if len(ids) != 8 or len(set(ids)) != 8 or any(not d.strip() for d in ids):
        raise ValueError("Run inside the verified eight-GPU allocation")
    overrides["CUDA_VISIBLE_DEVICES"] = ",".join(ids[:job.ep])
    return kind, cmd, overrides


def session(args, folder):
    profile = Path(os.environ["B300_STATIC_PROFILE"])
    model = args.model.resolve()
    checked = read(args.preflight)
    if checked.get("status") != "passed" or not checked.get("strict"):
        raise RuntimeError("Run preflight.py --strict --model first")
    if checked.get("model") != preflight.check_model(model, args.model_id):
        raise RuntimeError("Model differs from strict preflight")
    index = checked["model"]
    if index.get("model_id") != args.model_id or not index.get("revision"):
        raise RuntimeError("Missing matching model pin. Use models.py fetch and repeat strict preflight.")
    import importlib.util
    runtime = Path(importlib.util.find_spec("sglang").origin).resolve().parent
    if (str(runtime) != checked["active_sglang"] or
            preflight.source_audit(runtime, ROOT/"OEPLB/src") != checked["source_sha256"]):
        raise RuntimeError("Stale SGLang patch or different environment")
    from_files = sorted((ROOT/"OEPLB/src").glob("*.py")) + sorted(HERE.glob("*.py"))
    conf = dict(model=str(model), index=index, baselines=args.baselines,
                profile_sha256=sha(profile) if args.model_id == "q235" and args.baselines == "default" else None,
                staging_mib=int(os.environ.get("B300_STAGING_MIB", "4096")),
                visible=os.environ.get("CUDA_VISIBLE_DEVICES"), versions=checked["versions"],
                sources={str(p.relative_to(ROOT)): sha(p) for p in from_files})
    dest = folder/"manifest.json"
    if dest.exists():
        data = read(dest)
        if data["config"] != conf or (args.until and data["end"] != deadline(args.until)):
            raise RuntimeError("Configuration, source or deadline changed. Keep the old run intact.")
        return data
    if not args.until:
        raise ValueError("First run requires --until with the real allocation deadline")
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    data = dict(created=utc(), code_sha=code, end=deadline(args.until), config=conf)
    write(dest, data)
    return data


def stop(proc):
    # Dedicated process group. Never signal an unrelated server or GPU job.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        start = time.monotonic()
        while time.monotonic()-start < 20:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except PermissionError:
                # macOS can report EPERM while a terminated child is reaped.
                proc.wait(timeout=15)
                return
            time.sleep(.25)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=15)


def ready(proc, url, model, log, limit):
    # /health_generate would advance the scheduler and contaminate the trial.
    http = build_opener(ProxyHandler({}))
    with log.open(errors="replace") as source:
        while time.time() < limit:
            if proc.poll() is not None:
                raise RuntimeError("Server stopped at startup, see server.log")
            if "The server is fired up and ready to roll!" in source.read():
                with http.open(url + "/model_info", timeout=10) as response:
                    info = json.load(response)
                if Path(info["model_path"]).resolve() != model.resolve() or not info["is_generation"]:
                    raise RuntimeError("Wrong server/model")
                return
            time.sleep(2)
    raise TimeoutError("Server startup deadline reached")


def run_one(args, folder, job, manifest):
    dest = folder/"runs"/job.key
    if dest.exists():
        dest.rename(dest.with_name(job.key + ".partial-" + str(time.time_ns())))
    dest.mkdir(parents=True)
    start = time.time()
    end = manifest["end"] - getattr(args, "archive_reserve_seconds", 45*60)
    path = folder/"inputs"/job.stream
    path.parent.mkdir(exist_ok=True)
    checksum = path.with_suffix(".sha256")
    if not path.exists():
        with path.with_suffix(".metadata.json").open("w") as log:
            subprocess.run([sys.executable, str(HERE/"workload.py"), "--model", str(args.model),
                            "--scenario", job.scenario, "--count", str(job.count),
                            "--input-len", str(job.input_len), "--output-len", str(job.output_len),
                            "--out", str(path)], check=True, stdout=log, timeout=900)
        checksum.write_text(sha(path))
    if sha(path) != checksum.read_text():
        raise ValueError("Frozen input changed")
    url = f"http://127.0.0.1:{args.port}"
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError("Port already in use, select a free --port")
    kind, cmd, env = command(job, args.model, args.port)
    write(dest/"launch.json", dict(argv=cmd, overrides=env))
    server = dest/"server.log"
    with server.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, **env})
        try:
            ready(proc, url, args.model, server, min(time.time()+1800, end))
            event(folder, "measuring", trial=job.key, pid=proc.pid)
            before = engine.audit(server, kind)
            write(dest/"before.json", before)
            if before["commits"] or before["eplb_updates"]:
                raise RuntimeError("Layout changed before measurement")
            args_client = [sys.executable, str(HERE/"client.py"), "--requests", str(path),
                           "--url", url, "--concurrency", str(job.concurrency), "--out", str(dest)]
            if job.suite == "pilot":
                args_client += ["--probes", "4"]
            with (dest/"client.log").open("w") as fp:
                subprocess.run(args_client, stdout=fp, stderr=subprocess.STDOUT,
                               check=True, timeout=max(1, end-time.time()))
            if proc.poll() is not None:
                raise RuntimeError("Server stopped during measurement")
            audit = engine.audit(server, kind)
            write(dest/"audit.json", audit)
            if (job.model_id == "v3" and kind == "aero" and
                    "v3 audit passed" not in server.read_text(errors="replace")):
                raise RuntimeError("Missing V3 layer/weight audit evidence")
            if (job.model_id == "q235" and kind == "aero" and
                    "qwen audit passed" not in server.read_text(errors="replace")):
                raise RuntimeError("Missing Qwen live expert weight/scale audit evidence")
            if not audit["active"]:
                raise RuntimeError("No evidence of requested backend, see audit.json")
            if job.suite == "prefill":
                if kind == "aero" and audit["migration_outcome"] not in (
                        "committed", "committed_with_skips", "policy_noop"):
                    raise RuntimeError(f"Check prefill migration audit: {audit['migration_outcome']}")
                if kind == "eplb" and not audit["eplb_updates"]:
                    raise RuntimeError("No dynamic EPLB rebalance during prefill")
            if job.method in VARIANTS and (
                f"[B300] variant={job.method}" not in server.read_text(errors="replace")
                or set(audit["states"]) != {"FIXED"}):
                raise RuntimeError("Fixed policy not confirmed")
            summary = read(dest/"summary.json")
            if not summary["valid"] or (summary["count"], summary["scenario"], summary["input_len"],
                                        summary["output_len"]) != (job.count, job.scenario,
                                                                   job.input_len, job.output_len):
                raise RuntimeError("Incomplete or different stream")
        finally:
            stop(proc)
    index = manifest["config"]["index"]
    result = dict(**dataclasses.asdict(job), code_sha=manifest["code_sha"], audit=audit,
                  model_revision=index["revision"], index_sha256=index["index_sha256"],
                  model_backend="deepep-fp8",
                  staging_mib=manifest["config"]["staging_mib"], elapsed_s=time.time()-start)
    write(dest/"done.json", result)
    event(folder, "done", trial=job.key, req_s=summary["requests_per_s"],
          elapsed_s=round(result["elapsed_s"], 1), commits=audit["commits"], warnings=audit["warnings"])


def check_pilot(folder, model_id="q235", baselines="default"):
    reference = None
    for job in trials(["pilot"], model_id, baselines=baselines):
        done = folder/"runs"/job.key/"done.json"
        if not done.exists():
            raise RuntimeError("Complete pilot before starting formal trials")
        report = read(done)["audit"]
        if (job.method == "aero" and not report["commits"]) or (
                job.method == "eplb" and not report["eplb_updates"]):
            raise RuntimeError("Pilot did not exercise rebalancing. Inspect duration, staging and logs")
        if not read(done.parent/"summary.json")["probes_match"]:
            raise RuntimeError("Pilot probe mismatch")
        probes = [json.loads(line) for line in (done.parent/"probes_before.jsonl").read_text().splitlines()]
        values = [(r["index"], r["input_sha256"], r["output_sha256"]) for r in probes]
        if reference is None:
            reference = values
        if len(values) != 4 or values != reference:
            raise RuntimeError("Serial probe changed across methods. Inspect pilot pairs before proceeding.")


def execute(args, suites):
    folder = args.run_dir.expanduser().resolve()
    if folder == ROOT or ROOT in folder.parents:
        raise ValueError("Choose private storage outside Git")
    os.umask(0o077)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ.setdefault("B300_STATIC_PROFILE", str(
            ROOT/"B300/profiles/logical_count_235b.json"))
        manifest = session(args, folder)
        for suite in suites:
            if suite != "pilot":
                check_pilot(folder, args.model_id, args.baselines)
            for trial in trials([suite], args.model_id, args.through_block, args.baselines):
                if (folder/"runs"/trial.key/"done.json").is_file():
                    continue
                if (folder/"STOP").exists() or time.time() >= manifest["end"]-90*60:
                    event(folder, "paused", next_trial=trial.key)
                    return
                event(folder, "starting", trial=trial.key)
                try:
                    run_one(args, folder, trial, manifest)
                except BaseException as exc:
                    event(folder, "failed", trial=trial.key, error=type(exc).__name__)
                    raise
            if suite == "pilot":
                check_pilot(folder, args.model_id, args.baselines)
            event(folder, "suite_complete", suite=suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run"])
    parser.add_argument("--suite", choices=[*SUITES, "all"], default="pilot")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-id", choices=["q235", "v3"], default="q235")
    parser.add_argument("--through-block", type=int, choices=[1, 2, 3], help="cumulative block limit")
    parser.add_argument("--baselines", choices=["default", "dynamic", "identity"], default="default",
                        help="Drop unsupported static or both EPLB controls in a new, documented session")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--until", help="actual allocation end with UTC offset, required at first run")
    parser.add_argument("--port", type=int, default=31080)
    args = parser.parse_args()
    suites = available(args.model_id) if args.suite == "all" else [args.suite]
    if args.action == "plan":
        jobs = list(trials(suites, args.model_id, args.through_block, args.baselines))
        for job in jobs:
            print(f"{job.model_id} {job.key:36} EP{job.ep} n={job.count} {job.input_len}/{job.output_len} C={job.concurrency}")
        print(f"{len(jobs)} fresh starts at most, in priority order. Deadline takes precedence.")
        return
    if not all((args.run_dir, args.model, args.preflight)):
        parser.error("run requires --run-dir, --model and --preflight")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    execute(args, suites)


if __name__ == "__main__":
    main()
