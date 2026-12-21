"""Run one threshold variant of the original fixed multi-token Qwen Prover flow."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

if __package__:
    from . import run, patch_modern_aero
else:
    import run, patch_modern_aero


def install(root, dest, reference, archived, threshold):
    package = dest / "sglang"
    shutil.copytree(root / "runtime/python/sglang", package, ignore=shutil.ignore_patterns("__pycache__"))
    # Recreate each source file covered by the archived strict audit before
    # changing the threshold. Current installed files are used if identical.
    repaired = []
    for rel, expected in archived["source_sha256"].items():
        target = package / rel
        if run.sha(target) == expected:
            continue
        prefix = "srt/managers/pb_oeplb/"
        if not rel.startswith(prefix):
            raise ValueError("Cannot reconstruct original upstream runtime")
        old = subprocess.check_output(["git","show",
            reference["code_sha"]+":OEPLB/src/"+rel.removeprefix(prefix)],cwd=run.ROOT)
        target.write_bytes(old)
        if run.sha(target) != expected:
            raise ValueError("Archived source digest differs")
        repaired.append(rel)
    for rel, expected in archived["source_sha256"].items():
        if run.sha(package/rel)!=expected:
            raise ValueError("Strict audited source differs")

    folder = package / "srt/managers/pb_oeplb"
    planner = folder / "paper_planner.py"
    controller = folder / "controller.py"
    patch_modern_aero.replace(planner,
        ("remaining > 1",f"remaining > {threshold}"),
        ("peak - stats.lower_bounds[layer] >= 2 * block",
         f"peak - stats.lower_bounds[layer] >= {threshold+1} * block"),
        ("    checks: int\n","    checks: int\n    queue_remaining: int = 0\n"),
        ("return SwapPlan(placement, swaps, steps, checks)",
         "return SwapPlan(placement, swaps, steps, checks, len(queue))"))
    anchor = "        self._clear_loads()\n        if self._rank == 0:\n            logger.info(\"[AERO] window="
    diagnostic = f'''        if self._rank == 0 and plan is not None:
            import numpy as np
            indices = np.take_along_axis(np.argsort(mapping, axis=1), plan.placement, axis=1)
            residual = compute_headroom(np.take_along_axis(work, indices, axis=1), self.ep_size, blocks)
            logger.info("[B300-STOP] window=%d threshold={threshold} reason=%s residual_ratio=%.9g residual_blocks=%d residual_eligible=%d post_peak_sum=%d",
                        self.window_count, "budget" if plan.queue_remaining else "queue_exhausted",
                        residual.ratios.max(initial=0.0), residual.remaining_blocks.max(initial=0),
                        int(residual.eligible.sum()), int(residual.gpu_loads.max(axis=1).sum()))
'''
    patch_modern_aero.replace(controller,(anchor,diagnostic+anchor))
    return dict(restored_from_reference=repaired,planner_sha256=run.sha(planner),
                controller_sha256=run.sha(controller),threshold=threshold)


def launch(args):
    root = args.root.resolve()
    private = root / "private"
    ref = private / "q235-02"
    reference = run.read(ref / "manifest.json")
    run.check_pilot(ref)
    args.model = Path(reference["config"]["model"])
    args.model_id = "q235"
    args.baselines = "default"
    args.preflight = private / "q235.prefill.strict.json"
    os.environ["B300_STATIC_PROFILE"] = str(run.HERE/"profiles/logical_count_235b.json")
    folder = private / args.session
    folder.mkdir()
    manifest = run.session(args,folder)
    for k,v in reference["config"].items():
        if k!="sources" and manifest["config"][k]!=v:
            raise ValueError("Changed historical configuration "+k)
    if manifest["end"]!=reference["end"] or manifest["end"]-time.time()<8100:
        raise TimeoutError("Check original deadline")
    archived=run.read(private/"q235.strict.q235-02.json")
    runtime=root/"runtime"/args.session
    evidence=install(root,runtime,reference,archived,args.threshold)
    run.write(folder/"threshold.json",dict(evidence,reference=reference["code_sha"]))
    job=run.Trial("main",8,4096,1024,32,128,1,"prover","aero")
    (folder/"inputs").mkdir()
    for suffix in (".jsonl",".sha256",".metadata.json"):
        path=(ref/"inputs"/job.stream).with_suffix(suffix)
        shutil.copyfile(path,folder/"inputs"/path.name)
    original=run.command

    def command(trial,model,port):
        kind,argv,env=original(trial,model,port)
        env["PYTHONPATH"]=str(runtime)+os.pathsep+os.environ["PYTHONPATH"]
        return kind,argv,env

    run.command=command
    try:
        run.event(folder,"starting",trial=job.key)
        run.run_one(args,folder,job,manifest)
    except BaseException as exc:
        run.event(folder,"failed",trial=job.key,error=type(exc).__name__)
        raise
    finally:
        run.command=original


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--until",required=True)
    p.add_argument("--threshold",type=int,choices=(0,2),required=True)
    p.add_argument("--session",required=True)
    p.add_argument("--port",type=int,default=31080)
    args=p.parse_args()
    if not args.session.startswith(f"q235-stop-{args.threshold}-") or Path(args.session).name!=args.session:
        raise ValueError("Use new threshold-specific session")
    os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    with (args.root/"private/.campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch(args)
