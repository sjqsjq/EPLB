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
    from . import run, patch_modern_aero
else:
    import run, patch_modern_aero


FIXED = ("fixed16", "fixed32", "fixed64")


PROOF = """
        from pathlib import Path as _Path
        import json as _json
        import hashlib as _hashlib
        _source = _Path(self.server_args.init_expert_location).read_bytes()
        _wanted = _json.loads(_source)["physical_to_logical_map"]
        _table = get_global_expert_location_metadata()
        if (self.server_args.enable_eplb or self.pb_oeplb_controller is not None or
                self.server_args.ep_num_redundant_experts or
                _table.physical_to_logical_map_cpu.tolist() != _wanted or
                _table.physical_to_logical_map.cpu().tolist() != _wanted):
            raise ValueError("Wrong static placement after load")
        logger.info("[B300] static map verified rank=%d sha=%s", self.moe_ep_rank,
                    _hashlib.sha256(_source).hexdigest())
"""


def static_args(args, folder, trial, original):
    if not args.calibration or not re.fullmatch("q235-calibration-[0-9]+", args.calibration):
        raise ValueError("Missing calibration")
    source = args.root / "private" / args.calibration
    path = source / (trial.method+".json")
    stats = run.read(source / (trial.method+".stats.json"))
    table = run.read(path)["physical_to_logical_map"]
    if (run.sha(path)!=stats["sha256"] or len(table)!=94 or
            any(sorted(row)!=list(range(128)) for row in table)):
        raise ValueError("Invalid assignment")
    target = args.root / "runtime" / folder.name
    shutil.copytree(args.root / "runtime/python/sglang",target / "sglang",
                    ignore=shutil.ignore_patterns("__pycache__"))
    runner = target / "sglang/srt/model_executor/model_runner.py"
    anchor = "        self.load_model()"
    patch_modern_aero.replace(runner,(anchor,anchor+PROOF))
    _, cmd, env = original(dataclasses.replace(trial, method="identity"), args.model, args.port)
    cmd += ["--init-expert-location",str(path)]
    env.update(PYTHONPATH=str(target)+os.pathsep+os.environ["PYTHONPATH"])
    run.write(folder / "static.json",dict(mapping=stats["sha256"],runner=run.sha(runner),
                                         calibration=args.calibration))
    return "static",cmd,env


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
    if method in FIXED + ("half",) and job.scenario != "switch":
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
        if method in FIXED:
            return old(trial, model, port)
        if method == "half":
            kind, cmd, env = old(dataclasses.replace(trial, method="aero"), model, port)
            i = cmd.index("--pb-oeplb-max-total-ops") + 1
            if cmd[i] != "300":
                raise ValueError("Unexpected reference budget")
            cmd[i] = "150"
            return kind, cmd, env
        if method in ("datafore", "moetuner"):
            return static_args(args,folder,trial,old)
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
    parser.add_argument("--method", required=True, choices=FIXED + ("half", "datafore", "moetuner"))
    parser.add_argument("--calibration")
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
