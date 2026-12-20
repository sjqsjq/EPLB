"""Single supplemental arm with the frozen, already validated Qwen stream."""
import argparse
import dataclasses
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time

if __package__:
    from . import run
else:
    import run


def launch(args):
    ref = args.root / "private/q235-prefill-01"
    base = run.read(ref / "manifest.json")
    run.check_pilot(ref)
    args.model = Path(base["config"]["model"])
    args.model_id = "q235"
    args.baselines = "default"
    args.preflight = args.root / "private/q235.prefill.strict.json"
    os.environ["B300_STATIC_PROFILE"] = str(run.HERE / "profiles/logical_count_235b.json")
    method = args.method
    job = run.Trial("prefill", 8, 8192, 1024, 1, 128, 1, args.scenario, method)
    if method in ("fixed16", "half") and job.scenario != "switch":
        raise ValueError("Expected switch")
    folder = args.root / "private" / args.session
    folder.mkdir()
    manifest = run.session(args, folder)
    for k, v in base["config"].items():
        if k != "sources" and manifest["config"][k] != v:
            raise ValueError("Changed configuration " + k)
    if base["end"] != manifest["end"] or manifest["end"] - time.time() < 8100:
        raise TimeoutError("Check deadline")
    (folder / "inputs").mkdir()
    for suffix in (".jsonl", ".sha256", ".metadata.json"):
        p = (ref / "inputs" / job.stream).with_suffix(suffix)
        shutil.copyfile(p, folder / "inputs" / p.name)
    old = run.command

    def command(trial, model, port):
        if method == "fixed16":
            return old(trial, model, port)
        if method == "half":
            kind, cmd, env = old(dataclasses.replace(trial, method="aero"), model, port)
            i = cmd.index("--pb-oeplb-max-total-ops") + 1
            if cmd[i] != "300":
                raise ValueError("Unexpected reference budget")
            cmd[i] = "150"
            return kind, cmd, env
        raise ValueError(method)

    run.command = command
    try:
        run.event(folder, "starting", trial=job.key)
        run.run_one(args, folder, job, manifest)
    except BaseException as exc:
        run.event(folder, "failed", trial=job.key, error=type(exc).__name__)
        raise
    finally:
        run.command = old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--until", required=True)
    parser.add_argument("--port", type=int, default=31080)
    parser.add_argument("--session", required=True)
    parser.add_argument("--method", required=True, choices=("fixed16", "half"))
    parser.add_argument("--scenario", default="switch", choices=run.ALL)
    args = parser.parse_args()
    args.root = args.root.resolve()
    if not re.fullmatch("q235-[a-z0-9-]{1,55}", args.session) or run.ROOT in args.root.parents:
        raise ValueError("Invalid private session")
    os.umask(0o077)
    with (args.root / "private/.campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
