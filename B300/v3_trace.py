"""Fixed-rank, single-request comparison of V3 layouts. Never a timing run."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

if __package__:
    from . import engine, run
else:
    import engine
    import run


def patch(src, dest):
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__"))
    srt = dest / "sglang/srt"
    shutil.copyfile(run.HERE / "v3_trace_hooks.py", srt / "v3_trace_hooks.py")

    def change(path, anchor, replaced):
        path = srt / path
        text = path.read_text()
        if text.count(anchor) != 1:
            raise ValueError(f"trace anchor changed in {path.name}")
        path.write_text(text.replace(anchor, replaced))

    runner = "model_executor/model_runner.py"
    start = "        if self.pb_oeplb_controller is not None:\n            self.pb_oeplb_controller.on_forward_pass_"
    change(runner, start + "start(forward_batch)",
           "        from sglang.srt import v3_trace_hooks as trace\n"
           "        probing = trace.begin(self.pb_oeplb_controller, forward_batch)\n"
           + start.replace("if self", "if not probing and self") + "start(forward_batch)")
    change(runner, start + "end(forward_batch)",
           start.replace("if self", "if not probing and self") + "end(forward_batch)")
    anchor = "        if sbo_overlap_dispatch_flag:\n            shared_output = None"
    change("models/deepseek_v2.py", anchor,
           "        from sglang.srt import v3_trace_hooks as trace\n"
           "        trace.route(self.layer_id, hidden_states, topk_output)\n" + anchor)
    anchor = "    ep_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out)"
    change("layers/moe/moe_runner/deep_gemm.py", anchor,
           "    from sglang.srt import v3_trace_hooks as trace\n"
           "    trace.experts(hidden_states, topk_ids, output_index, topk_weights)\n" + anchor)
    anchor = "        self.handle = None\n        self.src2dst = None\n        return hidden_states"
    change("layers/moe/token_dispatcher/deepep.py", anchor,
           "        from sglang.srt import v3_trace_hooks as trace\n"
           "        trace.combine(output, hidden_states)\n" + anchor)


def read_layout(folder, stage):
    first = folder / f"{stage}.0.json"
    if not all(run.sha(first) == run.sha(folder / f"{stage}.{r}.json") for r in range(8)):
        raise ValueError(f"{stage} layout disagrees across ranks")
    return first


def probes(folder, name, url, rows, expected=None):
    outputs = []
    layout = expected
    for idx in (0, 512, 1024, 1536):
        stage = f"{name}-{idx}"
        body = {"input_ids": rows[idx]["input_ids"], "data_parallel_rank": 0,
                "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
                "return_logprob": True, "top_logprobs_num": 5, "stream": False}
        req = urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        tmp = folder / "probe.tmp"
        tmp.write_text(stage)
        tmp.replace(folder / "probe")
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                info = json.load(response)["meta_info"]
        finally:
            (folder / "probe").unlink()
        here = read_layout(folder, stage)
        if layout is not None and run.sha(here) != run.sha(layout):
            raise ValueError("layout changed during probe or direct reload mismatch")
        layout = here
        if info["completion_tokens"] != 1 or info["prompt_tokens"] != 1024:
            raise ValueError("unexpected lengths")
        outputs.append(dict(index=idx, token=info["output_token_logprobs"][0][1],
                            logprobs=info["output_top_logprobs"]))
    run.write(folder / f"{name}-probe.json", outputs)
    return layout


def execute(root, folder, runtime, limit):
    model = root / "models/v3"
    stream = root / "private/v3-01/inputs/switch-2048-1024-1.jsonl"
    rows = [json.loads(line) for line in stream.open()]
    url = "http://127.0.0.1:31082"
    layout = None
    for arm in ("online", "direct"):
        cmd, overrides = engine.build(str(model), "aero" if arm == "online" else "identity",
                                      8, 31082, model_id="v3")
        if arm == "direct":
            cmd.extend(["--init-expert-location", str(layout), "--ep-dispatch-algorithm", "static"])
        overrides.update(AERO_VERIFY_MIGRATION_BYTES="1", V3_TRACE_DIR=str(folder),
                         PYTHONPATH=str(runtime))
        run.write(folder / f"{arm}-launch.json", dict(argv=cmd, overrides=overrides,
                                                     input_sha256=run.sha(stream)))
        log = folder / f"{arm}-server.log"
        run.event(folder, "starting", arm=arm)
        with log.open("wb") as out:
            proc = subprocess.Popen(cmd, env={**os.environ, **overrides}, start_new_session=True,
                                    stdout=out, stderr=subprocess.STDOUT)
            try:
                run.ready(proc, url, model, log, limit)
                if arm == "online":
                    run.event(folder, "original_probe")
                    initial = probes(folder, "original", url, rows)
                    probes(folder, "repeat", url, rows, initial)
                    work = folder / "workload"
                    work.mkdir()
                    run.event(folder, "diagnostic_workload")
                    with (work / "client.log").open("w") as fp:
                        subprocess.run([sys.executable, str(run.HERE / "client.py"), "--url", url,
                                        "--requests", str(stream), "--concurrency", "128", "--out", str(work)],
                                       stdout=fp, stderr=subprocess.STDOUT, check=True,
                                       timeout=max(1, limit-time.time()))
                    run.event(folder, "online_probe")
                    layout = probes(folder, arm, url, rows)
                    run.write(folder / "audit.json", engine.audit(log, "aero"))
                    if run.sha(layout) == run.sha(initial):
                        raise ValueError("no placement change")
                else:
                    run.event(folder, "direct_probe")
                    probes(folder, arm, url, rows, layout)
            finally:
                run.stop(proc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    args = ap.parse_args()
    root = Path(os.environ["AERO_ROOT"]).resolve()
    if not re.fullmatch(r"v3-[a-z0-9_-]{1,48}", args.session) or root == run.ROOT or run.ROOT in root.parents:
        raise ValueError("use a private V3 session")
    os.umask(0o077)
    folder = root / "private" / args.session
    runtime = root / "runtime" / (args.session + "-python")
    with (root / "private/.campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        limit = min(time.time()+1200, run.deadline(os.environ["END_UTC"]) - 7200)
        if time.time() >= limit:
            raise TimeoutError("too late to start")
        folder.mkdir(mode=0o700, exist_ok=False)
        try:
            run.write(folder / "sources.json", dict(code=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip(),
                driver=run.sha(Path(__file__)), hooks=run.sha(run.HERE / "v3_trace_hooks.py")))
            patch(root / "runtime/python", runtime)
            execute(root, folder, runtime, limit)
            run.event(folder, "trace_complete")
        except BaseException as exc:
            run.event(folder, "failed", error=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
