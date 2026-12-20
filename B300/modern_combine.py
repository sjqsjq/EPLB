"""Reproduce the first serial flip under two fixed, previously audited layouts."""
import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import modern, modern_layout, modern_pilot, models, run, v3_combine
    from .patch_modern_aero import replace
else:
    import modern, modern_layout, modern_pilot, models, run, v3_combine
    from patch_modern_aero import replace


def install(root, dest):
    modern_layout.install(root, dest)
    srt = dest / "sglang/srt"
    trace = srt / "managers/pb_oeplb/operand_trace.py"
    shutil.copyfile(run.HERE / "modern_combine_hooks.py", trace)
    hook = trace.with_name("modern.py")
    use = "from sglang.srt.managers.pb_oeplb import operand_trace"
    replace(hook,
            ("def end(batch):\n    if not _probe:", f"def end(batch):\n    {use}\n    operand_trace.finish()\n    if not _probe:"),
            ("    global _probe", f"    global _probe\n    {use}\n    operand_trace.start(batch)"),
            ("    _dispatch_audit.physical(_active, ids, layer)",
             f"    {use}\n    operand_trace.route(layer)\n    _dispatch_audit.physical(_active, ids, layer)"))
    dispatcher = srt / "layers/moe/token_dispatcher/deepep.py"
    anchor = "        hidden_states = self._quantize_dispatch_input(hidden_states)"
    done = "        self.src2dst = None\n        return hidden_states"
    replace(dispatcher,
            (anchor, f"        {use}\n        operand_trace.inputs(hidden_states, topk_ids, topk_weights)\n" + anchor),
            (done, f"        {use}\n        operand_trace.combined(hidden_states)\n" + done))
    runner = srt / "layers/moe/moe_runner/deep_gemm.py"
    anchor = "    ep_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out)\n\n    return DeepEPNormalCombineInput("
    replace(runner, (anchor, anchor.replace("\n\n", f"\n    {use}\n    operand_trace.local("
                                           "hidden_states, topk_ids, topk_weights, output_index, gather_out)\n\n")))
    return {p.name: run.sha(p) for p in (trace, hook, dispatcher, runner)}


def select(previous):
    mismatches = modern_layout.compare(previous)
    if any(mismatches["original_repeat"] + mismatches["online_direct"]):
        raise ValueError("Unstable controls")
    def read(name):
        return run.read(previous / f"{name}-probes.json")
    return next(i for i, (a, b) in enumerate(zip(read("original"), read("direct"))) if a != b)


def analyze(folder):
    import torch
    torch.set_num_threads(4)
    config = run.read(folder / "manifest.json")
    layer = config["layer"]
    mid = config["model"]
    def arm(stage):
        def load(kind, rank):
            return torch.load(folder / f"{stage}.{rank}.{kind}.pt", map_location="cpu", weights_only=True)
        table = torch.tensor(run.read(folder / f"{stage}.0.json")["physical_to_logical_map"][layer])
        ids, _ = load("route", 0)
        if ids.min() < 0 or ids.max() >= len(table):
            raise ValueError("Invalid physical route")
        shape = (8, 32, 6144) if mid == "glm53" else (6, 48, 5120)
        return (load("hidden", 0), table[ids], *v3_combine.reconstruct(load, *shape))
    a = arm("original")
    out = dict(original=a[-1])
    for stage in ("repeat", "direct"):
        b = arm(stage)
        out[stage] = b[-1]
        for key, x, y in zip(("input", "route", "expert", "gate", "combined", "fp32_partial", "bf16_partial"), a, b):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError("Incompatible operands")
            out[stage][key + "_diff"] = int((x != y).sum())
    return out


def execute(args, root, folder, limit):
    mid = args.model_id
    prev = root / "private" / args.layout
    data = run.read(prev / "manifest.json")
    model = root / "models" / mid
    stream = root / "private" / data["pilot"] / "switch.jsonl"
    if models.check_model(model, mid) != data["index"] or run.sha(stream) != data["stream"]:
        raise ValueError("Changed checkpoint or input")
    result = run.read(prev / "report.json")
    if result["dispatch"]["uncovered_commits"] or result["dispatch"]["first_mismatch_layer"] is not None:
        raise ValueError("Need verified layout")
    pos = select(prev)
    rows = [json.loads(x) for x in stream.read_text().splitlines()]
    original = modern_layout.check_layout(prev, "original")
    direct = modern_layout.check_layout(prev, "direct", modern_layout.check_layout(prev, "online"))
    left, right = [run.read(p)["physical_to_logical_map"] for p in (original, direct)]
    layer = next(i for i, (a, b) in enumerate(zip(left, right)) if a != b)
    source = root / "runtime" / args.session
    run.write(folder / "manifest.json", dict(
        model=mid, previous=args.layout, layer=layer, probe=pos, stream=data["stream"],
        code_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip(),
        hashes=install(root, source)))
    url = f"http://127.0.0.1:{args.port}"
    for arm, layout in (("original", original), ("direct", direct)):
        cmd = modern_pilot.command(mid, model, args.port)
        if arm == "direct":
            cmd += ["--init-expert-location", str(layout)]
        env = modern_pilot.flags("identity", mid)
        env.update(PYTHONPATH=str(source), B300_LAYOUT_DIR=str(folder), B300_LAYER=str(layer),
                   B300_FIRST_MOE="3" if mid == "glm53" else "0", B300_LAST_MOE=str(len(left)-1))
        run.event(folder, "starting", trial=arm)
        log = folder / f"{arm}.log"
        with log.open("wb") as fp:
            proc = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=fp,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                modern.ready(proc, url, model, min(limit, time.time() + 1800), log)
                for name in (("original", "repeat") if arm == "original" else ("direct",)):
                    modern_layout.probe(folder, name, url, rows, layout, [pos * 32])
                    if run.read(folder / f"{name}-probes.json") != [run.read(prev / f"{name}-probes.json")[pos]]:
                        raise ValueError(f"Failed to reproduce {name} probe")
                    if not all((folder / f"{name}.{i}.combine.pt").exists() for i in range(8)):
                        raise ValueError(f"Incomplete {name} evidence")
            finally:
                run.stop(proc)
    run.write(folder / "report.json", analyze(folder))



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model-id", choices=modern.NEW, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--port", type=int, default=31085)
    p.add_argument("--until", required=True)
    args = p.parse_args()
    private = args.root.resolve() / "private"
    if run.ROOT in private.parents or any(
        not re.fullmatch(args.model_id + r"-[a-z0-9_-]{1,50}", s) for s in (args.session, args.layout)
    ):
        raise ValueError("Require private model-specific sessions")
    os.umask(0o077)
    with (private / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        limit = run.deadline(args.until) - 7200
        if time.time() >= limit - 1800:
            raise TimeoutError("Insufficient allocation")
        folder = private / args.session
        folder.mkdir(exist_ok=False)
        try:
            execute(args, args.root.resolve(), folder, limit)
            run.event(folder, "trace_complete")
        except BaseException as exc:
            run.event(folder, "failed", error=type(exc).__name__)
            raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
