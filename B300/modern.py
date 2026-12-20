"""Native-only serving checks for newer architectures, isolated from the pinned AERO fork."""
import argparse
import csv
import fcntl
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

if __package__:
    from . import models, run
else:
    import models, run

NEW = ("v41flash", "glm53")
# Reuse one native server. These are compatibility/coverage runs, not paired AERO runs.
CASES = (("probe", "switch", 128, 1, 8), ("prover", "prover", 4096, 32, 128),
         ("switch", "switch", 4096, 32, 128))
PREFILL_CASES = (CASES[0], ("prover", "prover", 4096, 1, 128),
                 ("switch", "switch", 4096, 1, 128))
METRICS = ("scenario", "count", "input_len", "output_len", "concurrency", "workload_sha256",
           "requests_per_s", "output_tokens_per_s", "duration_s", "mean_ttft_ms", "p95_ttft_ms",
           "mean_tpot_ms", "p95_tpot_ms", "completed", "errors")


def launch(model, model_id, port, ep8):
    if model_id not in NEW or not 1 <= port <= 65535:
        raise ValueError("Select a new-stack model and valid local port")
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(model),
           "--host", "127.0.0.1", "--port", str(port), "--tp-size", "8",
           "--disable-radix-cache", "--disable-decode-cuda-graph",
           "--disable-prefill-cuda-graph", "--random-seed", "42"]
    if ep8:
        if model_id == "v41flash":
            # Vision A2A requires MegaMoE. All frozen workloads here are text-only.
            cmd.append("--language-model-only")
        cmd += ["--ep-size", "8", "--moe-a2a-backend", "deepep", "--deepep-mode", "normal"]
    return cmd


def runtime_env(model_id):
    env = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # SGLang 1.0.1 captures a separate late-layer graph after startup on V4.1.
    if model_id == "v41flash":
        env["SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS"] = "0"
    return env


def ready(proc, url, model, limit, server_log=None):
    http = run.build_opener(run.ProxyHandler({}))
    while time.time() < limit:
        if proc.poll() is not None:
            raise RuntimeError("Native server exited. Inspect server.log and the installed model registry.")
        if server_log and "The server is fired up and ready to roll!" not in server_log.read_text(errors="replace"):
            time.sleep(3)
            continue
        for route in ("/model_info", "/get_model_info"):
            try:
                with http.open(url+route, timeout=5) as response:
                    info = run.json.load(response)
            except (OSError, ValueError):
                continue
            if Path(info.get("model_path", "")).resolve() != model.resolve():
                raise RuntimeError("Wrong native checkpoint")
            return
        time.sleep(3)
    raise TimeoutError("Native server did not become ready")


def export(folder, dest, meta):
    rows = []
    for case, *_ in CASES:
        path = folder/case/"summary.json"
        if path.exists() and (folder/case/"done.json").exists():
            s = run.read(path)
            if not s["valid"]:
                raise ValueError("Invalid measurement")
            rows.append(dict(method="native_only", case=case, **meta, **{k:s[k] for k in METRICS}))
    if rows:
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest/"summary.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(dest/"summary.csv")


def execute(args, root, model, cmd):
    mid = args.model_id
    cases = PREFILL_CASES if args.prefill else CASES
    end = run.deadline(args.until)
    private = root/"private"
    folder = private/args.session
    out = run.HERE/"results"/args.session
    if not args.session.startswith(mid+"-") or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,60}", args.session):
        raise ValueError("Use a new model-prefixed session, e.g. glm53-01")
    if root == run.ROOT or run.ROOT in root.parents:
        raise ValueError("Private storage must be outside the checkout")
    os.umask(0o077)
    private.mkdir(parents=True, exist_ok=True)
    index = models.check_model(model, mid)
    version = importlib.metadata.version("sglang")
    src = Path(importlib.util.find_spec("sglang").origin).resolve()
    if not index["revision"] or version.startswith("0.5.6") or (root/"runtime/python").resolve() in src.parents:
        raise ValueError("Use a pinned checkpoint and an independent modern SGLang environment")
    import torch
    if torch.cuda.device_count() != 8:
        raise RuntimeError("Expected 8 visible GPUs")
    meta = dict(model_id=mid, model_revision=index["revision"], sglang=version,
                topology="TP8-EP8" if args.ep8 else "TP8",
                code_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip())
    with (private/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if time.time() >= end-5400 or out.exists():
            raise RuntimeError("Insufficient time or existing output. Never overwrite an earlier session.")
        folder.mkdir(exist_ok=False)
        run.write(folder/"manifest.json", dict(**meta, argv=cmd, end=end, index=index, runtime=str(src), env=runtime_env(mid)))
        run.event(folder, "preparing", model=mid)
        try:
            for case, scenario, count, output, _ in cases:
                path = folder/(case+".jsonl")
                with (folder/(case+".metadata.json")).open("w") as log:
                    subprocess.run([sys.executable, str(run.HERE/"workload.py"), "--model", str(model),
                                    "--scenario", scenario, "--count", str(count), "--input-len", "1024",
                                    "--output-len", str(output), "--out", str(path)], stdout=log, check=True,
                                   timeout=max(1, min(900, end-time.time()-2700)))
            if time.time() >= end-5400 or (folder/"STOP").exists():
                run.event(folder, "paused")
                return
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", args.port))
            url = f"http://127.0.0.1:{args.port}"
            run.event(folder, "starting", model=mid)
            with (folder/"server.log").open("wb") as log:
                proc = subprocess.Popen(cmd, start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, **runtime_env(mid)})
                try:
                    ready(proc, url, model, min(time.time()+2100, end-2700), folder/"server.log")
                    for case, _, _, _, concurrency in cases:
                        if time.time() >= end-5400 or (folder/"STOP").exists():
                            run.event(folder, "paused", next_trial=case)
                            return
                        dest = folder/case
                        dest.mkdir()
                        run.event(folder, "measuring", trial=case)
                        client = [sys.executable, str(run.HERE/"client.py"), "--url", url, "--requests",
                                  str(folder/(case+".jsonl")), "--concurrency", str(concurrency), "--out", str(dest)]
                        if case == "probe":
                            client += ["--probes", "4"]
                        with (dest/"client.log").open("w") as log2:
                            subprocess.run(client, stdout=log2, stderr=subprocess.STDOUT, check=True,
                                           timeout=max(1, end-time.time()-2700))
                        if proc.poll() is not None or not run.read(dest/"summary.json")["valid"]:
                            raise RuntimeError("Native coverage incomplete")
                        run.write(dest/"done.json", dict(**meta, method="native_only", case=case))
                        export(folder, out, meta)
                finally:
                    run.stop(proc)
            run.event(folder, "suite_complete", model=mid)
        except BaseException as exc:
            run.event(folder, "failed", error=type(exc).__name__)
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run"])
    p.add_argument("--model-id", choices=NEW, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--until")
    p.add_argument("--session")
    p.add_argument("--prefill", action="store_true", help="native coverage with exactly one output token")
    p.add_argument("--ep8", action="store_true")
    p.add_argument("--port", type=int, default=31081)
    a = p.parse_args()
    root = a.root.expanduser().resolve() if a.root else Path("$AERO_ROOT")
    model = root/"models"/a.model_id
    cmd = launch(model, a.model_id, a.port, a.ep8)
    if a.action == "plan":
        print(" ".join(cmd))
        for case in (PREFILL_CASES if a.prefill else CASES):
            print("native_only", *case)
        return
    if not (a.root and a.until and a.session):
        p.error("run needs --root, --until and --session")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    execute(a, root, model, cmd)


if __name__ == "__main__":
    main()
