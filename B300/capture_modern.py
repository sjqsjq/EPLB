"""Collect a separate, untimed DP8/EP8 native trace for chronological replay."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time
from urllib.request import Request, ProxyHandler, build_opener

if __package__:
    from . import modern, models, run
else:
    import modern, models, run


def launch(model, mid, port):
    return modern.launch(model, mid, port, True) + [
        "--attn-dp-size", "8", "--disable-shared-experts-fusion",
        "--expert-distribution-recorder-mode", "per_pass",
        "--chunked-prefill-size", "16384",
    ]


def recorder_request(url, action, key):
    if not key or action not in ("start", "stop", "dump"):
        raise ValueError("Invalid recorder control")
    return Request(url + "/" + action + "_expert_distribution_record", data=b"",
                   headers={"Authorization": f"Bearer {key}"}, method="POST")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=modern.NEW, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--until", required=True)
    parser.add_argument("--port", type=int, default=31082)
    args = parser.parse_args()
    mid = args.model_id
    root = args.root.resolve()
    if root == run.ROOT or run.ROOT in root.parents:
        raise ValueError("use private storage outside Git")
    if not re.fullmatch(mid + r"-[a-z0-9_-]{1,48}", args.session):
        raise ValueError("use a new model-prefixed session")
    limit = run.deadline(args.until) - 2700
    if time.time() >= limit - 2700:
        raise RuntimeError("insufficient time")
    model = root/"models"/mid
    index = models.check_model(model, mid)
    overlay = root/"runtime/modern-capture"
    recorder = overlay/"sglang/srt/eplb/expert_distribution.py"
    if "native recorder requires unique DP8 inputs" not in recorder.read_text():
        raise RuntimeError("patch the independent modern capture copy first")
    private = root/"private"
    folder = private/args.session
    cmd = launch(model, mid, args.port)
    os.umask(0o077)
    with (private/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder.mkdir(exist_ok=False)
        run.write(folder/"launch.json", dict(argv=cmd, index=index, env=modern.runtime_env(mid), recorder_sha256=run.sha(recorder),
                  code_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip()))
        run.event(folder, "preparing", model=mid)
        stream = folder/"switch.jsonl"
        with (folder/"metadata.json").open("w") as file:
            subprocess.run([sys.executable, str(run.HERE/"workload.py"), "--model", str(model),
                            "--scenario", "switch", "--count", "2048", "--input-len", "1024",
                            "--output-len", "1", "--out", str(stream)], check=True, stdout=file, timeout=600)
        (folder/"recorder").mkdir()
        # 1.0.1 designates all three controls admin_force. Keep this service's
        # random key out of argv, manifests and the workload subprocess.
        key = secrets.token_urlsafe(32)
        env = dict(os.environ, SGLANG_ADMIN_API_KEY=key, PYTHONPATH=str(overlay), **modern.runtime_env(mid),
                   SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=str(folder/"recorder"))
        url = f"http://127.0.0.1:{args.port}"
        http = build_opener(ProxyHandler({}))

        def control(action):
            with http.open(recorder_request(url, action, key), timeout=90) as r:
                if r.status != 200:
                    raise RuntimeError("recorder control failed")

        run.event(folder, "starting", model=mid)
        with (folder/"server.log").open("wb") as log:
            proc = subprocess.Popen(cmd, env=env, start_new_session=True,
                                    stdout=log, stderr=subprocess.STDOUT)
            try:
                modern.ready(proc, url, model, min(limit, time.time()+2100), folder/"server.log")
                control("start")
                work = folder/"capture-workload"
                work.mkdir()
                run.event(folder, "capturing", model=mid)
                with (work/"client.log").open("w") as fp:
                    subprocess.run([sys.executable, str(run.HERE/"client.py"), "--url", url,
                                    "--requests", str(stream), "--concurrency", "128", "--out", str(work)],
                                   check=True, stdout=fp, stderr=subprocess.STDOUT,
                                   timeout=min(900, max(1, limit-time.time())))
                control("stop")
                control("dump")
                if len(list((folder/"recorder").glob("*.pt"))) != 8:
                    raise RuntimeError("missing rank recordings")
                run.event(folder, "captured", model=mid)
            except BaseException as exc:
                run.event(folder, "failed", error=type(exc).__name__)
                raise
            finally:
                run.stop(proc)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
