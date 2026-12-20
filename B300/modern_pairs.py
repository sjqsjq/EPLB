"""Independent EP8 prefill comparison on a verified SGLang 1.0.1 overlay."""

import argparse
import csv
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

if __package__:
    from . import client, engine, modern, modern_pilot, models, run
else:
    import client, engine, modern, modern_pilot, models, run

ARMS = ("identity", "repeat", "aero")
SCENARIOS = ("prover", "book", "switch")
COUNT = 8192


def order(block, scenario):
    offset = (block - 1 + SCENARIOS.index(scenario)) % len(ARMS)
    return ARMS[offset:] + ARMS[:offset]


def verify_server(path, arm):
    log = path / "server.log"
    text = log.read_text(errors="replace")
    if "The server is fired up and ready to roll!" not in text or "Decoder tail graph: captured" in text:
        raise RuntimeError("Incomplete warmup or forbidden graph")
    if arm != "aero":
        if "[AERO]" in text or "swap(s) done" in text:
            raise RuntimeError("Unexpected baseline intervention")
        return {}
    audit = engine.audit(log, "aero")
    if (
        audit["migration_outcome"] not in ("committed", "policy_noop")
        or audit["alignment"] != 128
        or text.count("modern weights verified") != 8
        or audit["staging_skips"]
        or not audit["active"]
    ):
        raise RuntimeError(f"Unverified modern AERO run: {audit['migration_outcome']}")
    expected = None
    for rank in range(8):
        lines = [line for line in text.splitlines() if f" EP{rank} PID" in line]
        issues = [(int(m[1]), int(m[2])) for line in lines if (m := engine._ISSUE.search(line))]
        commits = [(int(m[1]), int(m[3])) for line in lines if (m := engine._COMMIT.search(line))]
        if (
            len(commits) != audit["commits"]
            or sum(n for _, n in issues) != audit["committed_pairs"]
            or commits != [(n, sum(x[1] for x in issues[: i + 1])) for i, (_, n) in enumerate(issues)]
            or (expected is not None and issues != expected)
        ):
            raise RuntimeError(f"Unverified issues and commits on rank {rank}")
        expected = issues
    return audit


def read_trial(path, config):
    s = run.read(path / "summary.json")
    if (
        not s["valid"]
        or not s["probes_match"]
        or s["errors"]
        or s["completed"] != COUNT
        or s["output_tokens"] != COUNT
        or s["input_len"] != 1024
        or s["output_len"] != 1
        or not math.isclose(s["requests_per_s"] * s["duration_s"], COUNT)
    ):
        raise ValueError("Incomplete or invalid token stream")
    rows = client.reference_rows(path, config)
    if not all(
        r["index"] == i
        and r["input_tokens"] == 1024
        and r["output_tokens"] == 1
        and not r.get("cached_tokens", 0)
        for i, r in enumerate(rows)
    ):
        raise ValueError("Wrong request order, lengths or unexpected cached tokens")
    if s["p95_ttft_ms"] != sorted(r["ttft_ms"] for r in rows)[math.ceil(0.95 * COUNT) - 1]:
        raise ValueError("P95 does not reproduce")

    def read_probes(stage):
        data = [json.loads(x) for x in (path / f"probes_{stage}.jsonl").read_text().splitlines()]
        if len(data) != 4 or any(
            r["index"] != i * COUNT // 4
            or r["output_tokens"] != 1
            or r["input_sha256"] != rows[r["index"]]["input_sha256"]
            for i, r in enumerate(data)
        ):
            raise ValueError("Unexpected serial probe")
        return [r["output_sha256"] for r in data]

    probes = read_probes("before")
    if probes != read_probes("after"):
        raise ValueError("Serial mismatch")
    return s, rows, probes


def gate(root, mid, pilot, port):
    model = root / "models" / mid
    source = root / "runtime/modern-aero" / "sglang/srt"
    previous = run.read(pilot / "manifest.json")
    if (
        importlib.metadata.version("sglang") != "1.0.1"
        or previous["index"] != models.check_model(model, mid)
        or previous["argv"] != modern_pilot.command(mid, model, port)
        or previous["client"] != run.sha(run.HERE / "client.py")
        or previous["driver"] != run.sha(run.HERE / "modern_pilot.py")
        or previous["stream"] != run.sha(pilot / "switch.jsonl")
        or any(run.sha(source / k) != h for k, h in previous["sources"].items())
    ):
        raise ValueError("Pilot source, model, stream or configuration changed")
    for arm in modern_pilot.ARMS:
        if not (pilot / arm / "done.json").exists():
            raise ValueError("Pilot incomplete")
        modern_pilot.validate(pilot, arm)
    return previous


def launch(folder, dest, arm, argv, mid, port, source, stream, config, limit):
    dest.mkdir()
    env = modern_pilot.flags(arm, mid)
    if env["AERO_VERIFY_MIGRATION_BYTES"] != "0":
        raise ValueError("Timing with byte audit forbidden")
    run.write(
        dest / "launch.json",
        dict(
            argv=argv,
            env=env,
            code_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip(),
        ),
    )
    url = f"http://127.0.0.1:{port}"
    model = Path(argv[argv.index("--model-path") + 1])
    label = dest.parent.name + "-" + arm
    run.event(folder, "starting", trial=label)
    with (dest / "server.log").open("wb") as log:
        proc = subprocess.Popen(
            argv,
            env=dict(os.environ, PYTHONPATH=str(source), **env),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            modern.ready(proc, url, model, min(time.time() + 2100, limit), dest / "server.log")
            run.event(folder, "measuring", trial=label)
            cmd = [
                sys.executable,
                str(run.HERE / "client.py"),
                "--requests",
                str(stream),
                "--url",
                url,
                "--concurrency",
                "128",
                "--probes",
                "4",
                "--out",
                str(dest),
            ]
            with (dest / "client.log").open("wb") as out:
                result = subprocess.run(
                    cmd,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    timeout=max(1, min(1800, limit - time.time())),
                )
            if proc.poll() is not None:
                raise RuntimeError("Service exited")
            audit = verify_server(dest, arm)
            run.write(dest / "audit.json", audit)
            result.check_returncode()
            s, _, probes = read_trial(dest, config)
            for other in dest.parent.iterdir():
                if (other / "done.json").exists() and run.read(other / "done.json")["probes"] != probes:
                    raise ValueError("Cross-arm probe mismatch")
            run.write(dest / "done.json", dict(probes=probes, arm=arm))
            run.event(
                folder, "done", trial=label, commits=audit.get("commits", 0), req_s=s["requests_per_s"]
            )
        finally:
            run.stop(proc)


def reduce_group(group, config, meta):
    trials = {}
    for arm in ARMS:
        dest = group / arm
        if not (dest / "done.json").exists():
            raise ValueError("Incomplete group")
        trials[arm] = read_trial(dest, config)
    ref, refrows, probes = trials["identity"]
    records = []
    for arm in ARMS:
        dest = group / arm
        s, rows, outputs = trials[arm]
        if outputs != probes:
            raise ValueError("Cross-arm serial mismatch")
        audit = verify_server(dest, arm)
        if audit != run.read(dest / "audit.json"):
            raise ValueError("Audit changed")
        base = dict(
            meta,
            method=arm,
            workload_sha256=config["workload_sha256"],
            count=COUNT,
            concurrency=128,
            input_len=1024,
            output_len=1,
            matches=round(COUNT * client.agreement(rows, refrows)),
            serial_matches=4,
        )
        for k in ("requests_per_s", "duration_s", "mean_ttft_ms", "p95_ttft_ms"):
            base[k] = s[k]
        for k in (
            "windows",
            "sampled_forwards",
            "searches",
            "candidate_checks",
            "planned_pairs",
            "issued_plans",
            "issued_pairs",
            "commits",
            "committed_pairs",
            "staging_skips",
            "host_ms",
        ):
            base[k] = audit.get(k, 0)
        base["outcome"] = audit.get("migration_outcome", "baseline")
        base["throughput_change_pct"] = 100 * (s["requests_per_s"] / ref["requests_per_s"] - 1)
        base["p95_change_pct"] = 100 * (s["p95_ttft_ms"] / ref["p95_ttft_ms"] - 1)
        records.append(base)
    return records


def execute(args, root, folder, limit):
    mid, scenario = args.model_id, args.scenario
    pilot = root / "private" / args.pilot
    previous = gate(root, mid, pilot, args.port)
    manifest = dict(
        pilot=args.pilot,
        evidence=previous,
        end=limit + 7200,
        sources={
            p.name: run.sha(p)
            for p in [
                Path(__file__),
                run.HERE / "workload.py",
                run.HERE / "modern.py",
                run.HERE / "engine.py",
                run.HERE / "run.py",
            ]
        },
    )
    if not folder.exists():
        folder.mkdir()
        run.write(folder / "manifest.json", manifest)
    if run.read(folder / "manifest.json") != manifest:
        raise ValueError("Changed session configuration")
    if time.time() > limit - 1200 or (folder / "STOP").exists():
        raise RuntimeError("Stop or insufficient time")
    stream = folder / (scenario + ".jsonl")
    if not stream.exists():
        run.event(folder, "preparing", trial=scenario)
        with (folder / f"{scenario}.metadata.json").open("xb") as out:
            subprocess.run(
                [
                    sys.executable,
                    str(run.HERE / "workload.py"),
                    "--model",
                    str(root / "models" / mid),
                    "--scenario",
                    scenario,
                    "--count",
                    str(COUNT),
                    "--input-len",
                    "1024",
                    "--output-len",
                    "1",
                    "--out",
                    str(stream),
                ],
                check=True,
                timeout=900,
                stdout=out,
            )
        run.write(folder / f"{scenario}.hash.json", dict(sha=run.sha(stream)))
    if run.read(folder / f"{scenario}.hash.json")["sha"] != run.sha(stream):
        raise ValueError("Workload changed")
    jobs, config = client.prepare(stream)
    config.update(concurrency=128, probes=4)
    del jobs
    group = folder / f"{scenario}-{args.block:02}"
    group.mkdir(exist_ok=True)
    for arm in order(args.block, scenario):
        if (group / arm / "done.json").exists():
            continue
        if (folder / "STOP").exists() or time.time() > limit - 600:
            raise RuntimeError("Stop or insufficient time")
        launch(
            folder,
            group / arm,
            arm,
            previous["argv"],
            mid,
            args.port,
            root / "runtime/modern-aero",
            stream,
            config,
            limit,
        )
    meta = dict(
        model_id=mid,
        model_revision=previous["index"]["revision"],
        runtime="1.0.1",
        pilot=args.pilot,
        scenario=scenario,
        block=args.block,
        order="-".join(order(args.block, scenario)),
    )
    rows = reduce_group(group, config, meta)
    run.write(group / "result.json", rows)
    exported = [row for path in sorted(folder.glob("*/result.json")) for row in run.read(path)]
    out = run.HERE / "results" / args.session
    out.mkdir(exist_ok=True)
    tmp = out / "summary.tmp"
    with tmp.open("w") as f:
        wr = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(exported)
    tmp.replace(out / "summary.csv")
    run.event(folder, "group_complete", trial=group.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model-id", choices=modern.NEW, required=True)
    p.add_argument("--pilot", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--scenario", choices=SCENARIOS, required=True)
    p.add_argument("--block", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--until", required=True)
    p.add_argument("--port", type=int, default=31083)
    args = p.parse_args()
    root = args.root.resolve()
    if (
        run.ROOT in (root / "private").parents
        or not re.fullmatch(args.model_id + r"-pairs-[a-z0-9_-]+", args.session)
        or not re.fullmatch(args.model_id + r"-modern-pilot-[a-z0-9_-]+", args.pilot)
    ):
        raise ValueError("Expected dedicated private session")
    os.umask(0o077)
    folder = root / "private" / args.session
    with (root / "private/.campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(args, root, folder, run.deadline(args.until) - 7200)
        except BaseException as exc:
            if folder.exists():
                run.event(folder, "failed", trial=args.scenario, error=type(exc).__name__)
            raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
