"""Non-timed 64-probe placement control for the SGLang 1.0.1 AERO overlay."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import Request, ProxyHandler, build_opener

if __package__:
    from . import engine, models, modern, modern_pilot, patch_modern_aero, run
else:
    import engine, models, modern, modern_pilot, patch_modern_aero, run

# The overlay is disposable. Keep all normal measurements free of filesystem checks.
FREEZE = """
from pathlib import Path
import json
_probe = False
_probe_dir = Path(os.environ["B300_LAYOUT_DIR"])
from .dispatch_audit import DispatchAudit
_dispatch_audit = DispatchAudit(_probe_dir)


def audit_send(ids):
    _dispatch_audit.send(_active, ids)



def start(runner, batch):
    global _probe
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    flag = _probe_dir / "phase"
    _probe = flag.is_file()
    if not _probe:
        _start(runner, batch)
        _dispatch_audit.begin(_active)
        return
    if _active is not None:
        _active.finish_pending_migration()
        _dispatch_audit.observe(_active)
    if not batch.is_extend_in_batch:
        return
    from sglang.srt.runtime_context import get_parallel
    rank = get_parallel().moe_ep_rank
    if batch.global_num_token_non_padded_cpu != (1024 if rank == 0 else 0):
        raise RuntimeError("Probe was not a fixed DP0 1024-token extend")
    name = flag.read_text()
    table = get_global_expert_location_metadata().physical_to_logical_map_cpu.long()
    path = _probe_dir / f"{name}.{rank}.json"
    if not path.exists():
        if not torch.equal(table.sort().values, torch.arange(table.shape[1]).expand_as(table)):
            raise RuntimeError("Invalid layout")
        path.write_text(json.dumps({"physical_to_logical_map": table.tolist()}))
    elif json.loads(path.read_text())["physical_to_logical_map"] != table.tolist():
        raise RuntimeError("Probe layout is not stationary")
    with (_probe_dir / f"{name}.{rank}.count").open("a") as f:
        f.write("1")


def end(batch):
    if not _probe:
        _dispatch_audit.finish(_active)
        _end(batch)
"""


def install(root, dest):
    source = root / "runtime/modern-aero"
    relative = Path("sglang/srt/managers/pb_oeplb/modern.py")
    if run.sha(source / relative) != run.sha(run.HERE / "modern_aero_hooks.py"):
        raise ValueError("Overlay changed")
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__"))
    hook = dest / relative
    auditor = hook.with_name("dispatch_audit.py")
    shutil.copyfile(run.HERE / "modern_dispatch_audit.py", auditor)
    dispatcher = dest / "sglang/srt/layers/moe/token_dispatcher/deepep.py"
    anchor = "        npu_quantization_opts = self._get_quantization_kwargs(buffer)"
    patch_modern_aero.replace(dispatcher, (anchor, anchor + "\n        _aero.audit_send(topk_ids)"))
    patch_modern_aero.replace(
        hook,
        ("def logical(ids):", "def logical(ids):\n    _dispatch_audit.logical(_active, ids)"),
        (
            "def physical(ids, layer, info):",
            "def physical(ids, layer, info):\n    _dispatch_audit.physical(_active, ids, layer)",
        ),
        ("def start(runner, batch):", "def _start(runner, batch):"),
        ("def end(batch):", "def _end(batch):"),
        (
            'diagnostic = os.getenv("AERO_VERIFY_MIGRATION_BYTES") == "1"',
            "diagnostic = False  # Full policy; IPC byte and mapping audits stay enabled.",
        ),
    )
    hook.write_text(hook.read_text() + FREEZE)
    compile(hook.read_text(), str(hook), "exec")
    return {p.name: run.sha(p) for p in (hook, dispatcher, auditor)}


def check_layout(folder, name, expected=None, count=64):
    paths = [folder / f"{name}.{r}.json" for r in range(8)]
    if len({run.sha(p) for p in paths}) != 1 or any(
        (folder / f"{name}.{r}.count").read_text() != "1" * count for r in range(8)
    ):
        raise ValueError("Missing probes or rank layout disagreement")
    if expected and run.sha(expected) != run.sha(paths[0]):
        raise ValueError("Loaded layout differs from the requested layout")
    return paths[0]


def probe(folder, name, url, rows, expected=None, indices=range(0, 2048, 32)):
    run.event(folder, "probing", trial=name)
    flag = folder / "phase"
    tmp = folder / "phase.tmp"
    tmp.write_text(name)
    tmp.replace(flag)
    http = build_opener(ProxyHandler({}))
    outputs = []
    try:
        for i in indices:
            body = dict(
                input_ids=rows[i]["input_ids"],
                routed_dp_rank=0,
                stream=False,
                sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=1),
            )
            req = Request(
                url + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            with http.open(req, timeout=120) as response:
                result = json.load(response)
            meta = result["meta_info"]
            if (
                meta["prompt_tokens"] != 1024
                or meta["completion_tokens"] != 1
                or len(result["output_ids"]) != 1
                or meta.get("cached_tokens", 0)
            ):
                raise RuntimeError("Probe length or cache mismatch")
            outputs.append(hashlib.sha256(json.dumps(result["output_ids"]).encode()).hexdigest())
        run.write(folder / f"{name}-probes.json", outputs)
    finally:
        flag.unlink(missing_ok=True)
    return check_layout(folder, name, expected, len(indices))


def verify_distribution(folder, totals):
    expected = [0] + totals
    records = {
        n: dict(cumulative_pairs=n, changed_slots=None, samples=set(), rows=0, checks=0, moved_hits=0)
        for n in expected
    }
    for rank in range(8):
        path = folder / f"dispatch-{rank}.jsonl"
        order = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            total = row["total"]
            agg = records[total]
            if row["kind"] == "layout":
                order.append(total)
                if agg["changed_slots"] not in (None, row["changed"]):
                    raise ValueError("Changed slot counts differ across ranks")
                agg["changed_slots"] = row["changed"]
                continue
            if row["kind"] != "sample" or total != order[-1] or row["rows"] <= 0:
                raise ValueError("Unattributed sample")
            if row["mismatches"] or row["first_layer"] is not None:
                raise ValueError(f"Dispatch mismatch at layer {row['first_layer']}")
            agg["samples"].add(row["forward"])
            for field in ("rows", "checks", "moved_hits"):
                agg[field] += row[field]
        if order != expected:
            raise ValueError("Missing or unexpected commit boundary")
    for values in records.values():
        values["samples"] = len(values["samples"])
    if not records[0]["checks"]:
        raise ValueError("No verified initial samples")
    return dict(
        layouts=list(records.values()),
        first_mismatch_layer=None,
        uncovered_commits=[i for i, n in enumerate(totals, 1) if not records[n]["moved_hits"]],
    )


def verify_moves(folder):
    log = folder / "online.log"
    audit = engine.audit(log, "aero")
    run.write(folder / "audit.json", audit)
    if audit["migration_outcome"] not in ("committed", "committed_with_skips") or not audit["searches"]:
        raise ValueError("Missing online placement change")
    data = log.read_text(errors="replace").splitlines()
    counts, seq = 0, None
    for rank in range(8):
        lines = [line for line in data if f" EP{rank} PID" in line]
        commits = [(int(m[1]), int(m[3])) for line in lines if (m := engine._COMMIT.search(line))]
        issued = [int(m[2]) for line in lines if (m := engine._ISSUE.search(line))]
        payloads = [
            int(m[1])
            for line in lines
            if (m := re.search(rf"IPC byte audit passed: rank={rank} tensors=(\d+)", line))
        ]
        if (
            len(commits) != audit["commits"]
            or len(commits) != len(payloads)
            or sum(issued) != audit["committed_pairs"]
            or seq is not None
            and seq != commits
            or [(n, sum(issued[: i + 1])) for i, n in enumerate(issued)] != commits
            or sum("published mapping audit passed" in line for line in lines) != len(commits)
        ):
            raise RuntimeError(f"Incomplete evidence on rank {rank}")
        counts += sum(payloads)
        seq = commits
    if not counts:
        raise RuntimeError("No verified tensors")
    distribution = verify_distribution(folder, [total for _, total in seq])
    run.write(folder / "dispatch.json", distribution)
    return dict(
        dispatch=distribution,
        commits=audit["commits"],
        pairs=audit["committed_pairs"],
        staging_skips=audit["staging_skips"],
        verified_tensors=counts,
    )


def compare(folder):
    out = {}
    for a, b in (
        ("original", "repeat"),
        ("original", "online"),
        ("original", "direct"),
        ("online", "direct"),
    ):
        x, y = [run.read(folder / f"{s}-probes.json") for s in (a, b)]
        if len(x) != 64 or len(y) != 64:
            raise ValueError("Missing probe outputs")
        out[a + "_" + b] = [
            sum(i != j for i, j in zip(x[k : k + 16], y[k : k + 16])) for k in range(0, 64, 16)
        ]
    return out


def execute(folder, args, limit):
    mid = args.model_id
    root = args.root.resolve()
    model = root / "models" / mid
    pilot = root / "private" / args.pilot
    source = root / "runtime" / args.session
    stream = pilot / "switch.jsonl"
    manifest = run.read(pilot / "manifest.json")
    index = models.check_model(model, mid)
    if (
        manifest["index"] != index
        or run.sha(stream) != manifest["stream"]
        or not (pilot / "aero/done.json").is_file()
    ):
        raise ValueError("Need matching complete modern pilot")
    for arm in modern_pilot.ARMS:
        modern_pilot.validate(pilot, arm)
    run.write(
        folder / "manifest.json",
        dict(
            hook_sha=install(root, source),
            index=index,
            code_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip(),
            stream=manifest["stream"],
            pilot=args.pilot,
        ),
    )
    rows = [json.loads(x) for x in stream.read_text().splitlines()]
    url = f"http://127.0.0.1:{args.port}"
    layout = None
    for arm in ("online", "direct"):
        cmd = modern_pilot.command(mid, model, args.port)
        env = modern_pilot.flags("aero" if arm == "online" else "identity", mid)
        env.update(
            PYTHONPATH=str(source),
            B300_LAYOUT_DIR=str(folder),
            AERO_VERIFY_MIGRATION_BYTES=str(int(arm == "online")),
        )
        if arm == "direct":
            cmd += ["--init-expert-location", str(layout)]
        log = folder / f"{arm}.log"
        run.write(folder / f"{arm}-launch.json", dict(argv=cmd, overrides=env))
        run.event(folder, "starting", trial=arm)
        with log.open("wb") as fp:
            proc = subprocess.Popen(
                cmd, env={**os.environ, **env}, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                modern.ready(proc, url, model, min(limit, time.time() + 1800), log)
                if arm == "online":
                    original = probe(folder, "original", url, rows)
                    probe(folder, "repeat", url, rows, original)
                    run.event(folder, "diagnostic_workload", trial=arm)
                    work = folder / "work"
                    work.mkdir()
                    client = [
                        sys.executable,
                        str(run.HERE / "client.py"),
                        "--url",
                        url,
                        "--requests",
                        str(stream),
                        "--concurrency",
                        "128",
                        "--out",
                        str(work),
                    ]
                    with (work / "client.log").open("wb") as out:
                        subprocess.run(
                            client,
                            stdout=out,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=max(1, min(900, limit - time.time())),
                        )
                    layout = probe(folder, arm, url, rows)
                    if run.sha(layout) == run.sha(original):
                        raise ValueError("Unchanged placement")
                    verify_moves(folder)
                else:
                    probe(folder, arm, url, rows, layout)
            finally:
                run.stop(proc)
    run.write(
        folder / "report.json",
        dict(scope="diagnostic_only", **verify_moves(folder), mismatches_per_16=compare(folder)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model-id", choices=modern.NEW, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--pilot", required=True)
    p.add_argument("--port", type=int, default=31085)
    p.add_argument("--until", required=True)
    args = p.parse_args()
    private = args.root.resolve() / "private"
    if run.ROOT in private.parents or any(
        not re.fullmatch(args.model_id + r"-[a-z0-9_-]{1,50}", s) for s in (args.session, args.pilot)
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
            execute(folder, args, limit)
            run.event(folder, "trace_complete")
        except BaseException as exc:
            run.event(folder, "failed", error=type(exc).__name__)
            raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
