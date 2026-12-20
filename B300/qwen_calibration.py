"""Capture paired raw and padded EP8 statistics using a separate code corpus."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

if __package__:
    from . import run, workload, client, engine, patch_modern_aero
else:
    import run, workload, client, engine, patch_modern_aero


CAPTURE = """
        if self._rank == 0 and samples:
            import numpy as _np
            _np.savez(__import__('os').path.join(__import__('os').environ['B300_WINDOWS'],
                      f'{self.window_count:04d}.npz'), raw=raw.cpu().numpy(), padded=work,
                      mapping=mapping, blocks=blocks, samples=samples,
                      planned=plan.placement if plan else mapping,
                      steps=plan.steps if plan else 0, checks=plan.checks if plan else 0)
"""


def prepare(root, folder, model, rev):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=run.ROOT)
    files = git("ls-tree", "-r", "--name-only", rev, "OEPLB/src", "B300").decode().splitlines()
    files = [p for p in files if p.endswith(".py") and "/test_" not in p]
    source = b"\n\n".join(git("show", f"{rev}:{p}") for p in files)
    ids = tok.encode(source.decode(), add_special_tokens=False)
    if len(ids) <= 1024:
        raise ValueError("Short source")
    template = tok.apply_chat_template([{"role":"user","content":"Explain the Python excerpt.\nSPLIT_HERE"}],
                                       tokenize=False,add_generation_prompt=True)
    start, end = [tok.encode(x,add_special_tokens=False) for x in template.split("SPLIT_HERE")]
    size = 1024 - len(start) - len(end)
    seen = set()
    for path in (root / "private/q235-prefill-01/inputs").glob("*.jsonl"):
        with path.open() as fp:
            seen.update(json.loads(x)["input_sha256"] for x in fp)
    jobs, hashes = [], []
    for i in range(2048):
        first = i * (len(ids) - size) // 2048
        row = start + ids[first:first+size] + end
        digest = workload.digest(row)
        if len(row) != 1024 or digest in seen:
            raise ValueError("Overlap with frozen data")
        hashes.append(digest)
        meta = dict(index=i, input_tokens=1024, input_sha256=digest)
        params = dict(temperature=0, max_new_tokens=1, ignore_eos=True)
        jobs.append((meta, workload.encode(dict(input_ids=row, sampling_params=params, stream=True))))
    run.write(folder / "corpus.json", dict(code=rev,source_sha256=hashlib.sha256(source).hexdigest(),
              tokens=len(ids),unique=len(set(hashes)),stream=workload.digest(hashes)))
    return jobs


def execute(root, folder, limit):
    ref = root / "private/q235-prefill-01"
    manifest = run.read(ref / "manifest.json")
    model = Path(manifest["config"]["model"])
    if manifest["end"] != limit or limit - time.time() < 8100:
        raise TimeoutError("Check deadline")
    run.check_pilot(ref)
    run.event(folder, "preparing")
    jobs = prepare(root, folder, model, manifest["code_sha"])
    window = folder / "windows"
    window.mkdir()
    runtime = root / "runtime/python/sglang"
    dest = root / "runtime" / folder.name
    shutil.copytree(runtime, dest / "sglang", ignore=shutil.ignore_patterns("__pycache__"))
    controller = dest / "sglang/srt/managers/pb_oeplb/controller.py"
    if run.sha(controller) != run.sha(run.ROOT / "OEPLB/src/controller.py"):
        raise ValueError("Unverified controller")
    anchor = "            plan = build_swap_plan(work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)"
    patch_modern_aero.replace(controller,(anchor,anchor+CAPTURE))
    trial = run.Trial("calibration",8,2048,1024,1,128,1,"code","fixed16")
    _, cmd, env = run.command(trial, model, 31080)
    env.update(PYTHONPATH=str(dest)+os.pathsep+os.environ["PYTHONPATH"],B300_WINDOWS=str(window))
    run.write(folder/"launch.json",dict(argv=cmd,overrides=env,controller=run.sha(controller)))
    log = folder/"server.log"
    url = "http://127.0.0.1:31080"
    run.event(folder,"starting")
    with log.open("wb") as fp:
        server = subprocess.Popen(cmd,env={**os.environ,**env},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(server,url,model,log,min(limit-7200,time.time()+420))
            run.event(folder,"collecting")
            rows,_ = asyncio.run(client.measure(url+"/generate",jobs,128,1,180))
            run.write(folder/"responses.json",rows)
            if len(rows)!=2048 or any(r.get("output_tokens") != 1 or "error" in r for r in rows):
                raise ValueError("Incomplete calibration")
            audit = engine.audit(log,"aero")
            run.write(folder/"audit.json",audit)
            if not audit["active"] or not audit["commits"] or not list(window.glob("*.npz")):
                raise ValueError("Check calibration evidence")
        finally:
            run.stop(server)
    run.event(folder,"completed")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--until",required=True)
    p.add_argument("--session",required=True)
    args=p.parse_args()
    root=args.root.resolve()
    if not args.session.startswith("q235-calibration-") or Path(args.session).name != args.session or run.ROOT in root.parents:
        raise ValueError("Expected private calibration session")
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    os.umask(0o077)
    with (root/"private/.campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder=root/"private"/args.session
        folder.mkdir()
        try:
            execute(root,folder,run.deadline(args.until))
        except BaseException as exc:
            run.event(folder,"failed",error=type(exc).__name__)
            raise
