"""Closed-loop SGLang /generate benchmark. Freeze inputs with workload.py first.

Uses the native 0.5.6.post2 output_ids and meta_info protocol, never re-tokenized
text. Times the first HTTP submission through completion of the last stream.
Optional serial probes run outside this interval and may affect planner state.
Only per-request hashes, metadata and timing are written to the results.
"""
import argparse
import asyncio
import json
import math
import os
import statistics
import time
from pathlib import Path

if __package__:
    from .workload import RECIPE, digest, encode, scenario_order
else:
    from workload import RECIPE, digest, encode, scenario_order


def token_ids(value):
    return isinstance(value, list) and all(type(i) is int and i >= 0 for i in value)


def prepare(path):
    jobs, keys = [], []
    with Path(path).open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            spec = {k: row[k] for k in ("scenario", "count", "input_len", "output_len", "recipe")}
            if index == 0:
                config = spec
                if spec["recipe"] != RECIPE or min(spec["input_len"], spec["output_len"]) < 1:
                    raise ValueError("unexpected workload configuration")
                order = scenario_order(spec["scenario"], spec["count"])
            if (spec != config or row["index"] != index or
                    (row["phase"], row["domain"]) != next(order, None)):
                raise ValueError(f"unexpected workload order or settings at index {index}")
            ids = row["input_ids"]
            if (not token_ids(ids) or len(ids) != spec["input_len"] or
                    digest(ids) != row["input_sha256"]):
                raise ValueError(f"input integrity failure at index {index}")
            meta = {k: row[k] for k in ("index", "phase", "domain", "input_sha256")}
            meta["input_tokens"] = len(ids)
            params = dict(temperature=0, max_new_tokens=spec["output_len"], ignore_eos=True)
            jobs.append((meta, encode(dict(input_ids=ids, sampling_params=params, stream=True))))
            keys.append([index, row["phase"], row["domain"], row["input_sha256"], spec["output_len"]])
    if not jobs or len(jobs) != config["count"]:
        raise ValueError("empty or truncated workload")
    config.update(workload_sha256=digest(keys), unique_inputs=len({x[3] for x in keys}))
    return jobs, config


class StreamError(ValueError):
    """Only locally authored diagnostic strings may reach result files."""


async def read_stream(lines, prompt_length, output_length, sent, clock=time.perf_counter):
    ids, first_chunk = [], 0
    first = last = finish = None
    cached = None
    async for line in lines:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise StreamError("unexpected SSE format")
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        now = clock()
        obj = json.loads(raw)
        if "error" in obj or finish is not None:
            raise StreamError("server returned an error or data after finish")
        meta, chunk = obj["meta_info"], obj["output_ids"]
        if meta["prompt_tokens"] != prompt_length or not token_ids(chunk):
            raise StreamError("mismatched input length or invalid output IDs")
        n = meta["completion_tokens"]
        if type(n) is not int or not len(ids) <= n <= output_length:
            raise StreamError("invalid completion token count")
        if n > len(ids):
            if first is None:
                first, first_chunk = now, n
            last = now
        # By default output_ids is cumulative. Also support stream_output deltas.
        if len(chunk) == n and chunk[:len(ids)] == ids:
            ids = chunk
        elif len(ids) + len(chunk) == n:
            ids.extend(chunk)
        else:
            raise StreamError("inconsistent output IDs or missing streamed tokens")
        finish = meta["finish_reason"]
        cached = meta.get("cached_tokens")
    else:
        raise StreamError("missing [DONE]")
    if (not isinstance(finish, dict) or finish.get("type") != "length" or
            len(ids) != output_length or first is None):
        raise StreamError("early termination or wrong output length")
    result = dict(output_sha256=digest(ids), output_tokens=len(ids), first_chunk_tokens=first_chunk,
                cached_tokens=cached if type(cached) is int else None,
                ttft_ms=1000 * (first - sent),
                tpot_ms=1000 * (last - first) / (len(ids) - 1)
                if first_chunk == 1 and len(ids) > 1 else None)
    # Opt-in, private only. Old arms have whole-output hashes only.
    if os.environ.get("AERO_PRIVATE_PREFIX_DIGESTS") == "1":
        result["output_prefix_sha256"] = {str(k): digest(ids[:k]) for k in (1, 8, 16) if k < len(ids)}
    return result


async def measure(url, jobs, concurrency, output_len, timeout, *, scenario=None, idle_timeout=None):
    import aiohttp
    batches = (jobs,)
    if scenario == "prover_book":
        # prepare() validates the frozen stream. Keep both phases on one
        # service and one clock, including the time to drain all Prover jobs.
        split = next((i for i, (meta, _) in enumerate(jobs) if meta["domain"] == "book"), 0)
        if not split or any((meta["phase"], meta["domain"]) !=
                            ((0, "prover") if i < split else (1, "book"))
                            for i, (meta, _) in enumerate(jobs)):
            raise ValueError("expected a Prover segment followed by a BookCorpus segment")
        batches = (jobs[:split], jobs[split:])
    rows = []
    failed = False

    async def worker(queue, session):
        nonlocal failed
        while not failed:
            job = next(queue, None)
            if job is None:
                return
            meta, body = job
            sent = time.perf_counter()
            row = dict(meta, start_s=sent-start)
            try:
                async with session.post(url, data=body, allow_redirects=False) as resp:
                    if resp.status != 200:
                        raise StreamError(f"HTTP {resp.status}")
                    row.update(await read_stream(resp.content, row["input_tokens"], output_len, sent))
            except Exception as exc:
                failed = True
                row["error"] = str(exc) if isinstance(exc, StreamError) else type(exc).__name__
            row["end_s"] = time.perf_counter() - start
            rows.append(row)

    n = min(len(jobs), concurrency)
    for phase, batch in enumerate(batches):
        # A fully drained phase may leave early-completing HTTP connections
        # idle beyond the server's keep-alive timeout. Retire only the client
        # pool at the phase boundary; service state and clock stay continuous.
        async with aiohttp.ClientSession(headers={"Content-Type": "application/json"},
                                         connector=aiohttp.TCPConnector(limit=n),
                                         timeout=aiohttp.ClientTimeout(total=timeout, sock_read=idle_timeout)) as session:
            if phase == 0:
                start_ns = time.time_ns()
                start = time.perf_counter()
            queue = iter(batch)
            await asyncio.gather(*(worker(queue, session) for _ in range(min(n, len(batch)))))
            elapsed = time.perf_counter() - start
            end_ns = time.time_ns()
        if failed:
            break
    return sorted(rows, key=lambda r: r["index"]), dict(start_unix_ns=start_ns,
                                                      end_unix_ns=end_ns, duration_s=elapsed)


def agreement(actual, expected):
    if not actual or len(actual) != len(expected):
        raise ValueError("mismatched record counts")
    matches = 0
    for a, b in zip(actual, expected):
        if any(a[k] != b[k] for k in ("index", "input_sha256", "output_tokens")):
            raise ValueError("mismatched request identity or token count")
        matches += a["output_sha256"] == b["output_sha256"]
    return matches / len(actual)


def reference_rows(path, config):
    path = Path(path)
    summary = json.loads((path / "summary.json").read_text())
    if not summary["valid"] or any(summary[k] != config[k] for k in
                                   ("workload_sha256", "concurrency", "probes")):
        raise ValueError("reference must be valid with the same stream, concurrency and probes")
    rows = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    if len(rows) != config["count"] or digest([r["output_sha256"] for r in rows]) != summary["outputs_sha256"]:
        raise ValueError("reference is incomplete or corrupt")
    return rows


def summarize(config, rows, timing, probes_match=None, reference=None):
    ok = [r for r in rows if "error" not in r]
    count = config["count"]
    valid = len(ok) == len(rows) == count and (not config["probes"] or probes_match is True)
    elapsed = timing["duration_s"]
    summary = dict(config, **timing, valid=valid, requests=count, completed=len(ok),
                   errors=len(rows)-len(ok), unsubmitted=count-len(rows),
                   probes_match=probes_match, reference_match_rate=None,
                   merged_first_chunks=sum(r["first_chunk_tokens"] > 1 for r in ok),
                   output_tokens=sum(r["output_tokens"] for r in ok),
                   outputs_sha256=digest([r["output_sha256"] for r in ok]) if valid else None,
                   requests_per_s=count/elapsed if valid else None,
                   output_tokens_per_s=sum(r["output_tokens"] for r in ok)/elapsed if valid else None)
    if valid and reference is not None:
        summary["reference_match_rate"] = agreement(ok, reference)
    for metric in ("ttft_ms", "tpot_ms"):
        usable = valid and all(r[metric] is not None for r in ok)
        values = sorted(r[metric] for r in ok) if usable else []
        summary["mean_" + metric] = statistics.mean(values) if usable else None
        summary["p95_" + metric] = values[math.ceil(.95 * count) - 1] if usable else None
    return summary


async def run(args):
    jobs, config = prepare(args.requests)
    if args.probes > len(jobs):
        raise ValueError("probes cannot exceed request count")
    config.update(concurrency=args.concurrency, probes=args.probes)
    ref = reference_rows(args.reference, config) if args.reference else None
    url = args.url.rstrip("/") + "/generate"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("summary.json", "requests.jsonl",
                                             "probes_before.jsonl", "probes_after.jsonl")):
        raise FileExistsError("result files already exist, use a new directory")

    async def stage(name, items, concurrency):
        opts = {"scenario": "prover_book"} if (
            name == "requests" and config["scenario"] == "prover_book") else {}
        rows, timing = await measure(url, items, concurrency, config["output_len"], args.timeout, **opts)
        with (out / (name + ".jsonl")).open("xb") as stream:
            for row in rows:
                stream.write(encode(row) + b"\n")
        return rows, timing

    probes = [jobs[i * len(jobs) // args.probes] for i in range(args.probes)]
    probes_match = None
    if probes:
        before, _ = await stage("probes_before", probes, 1)
        if any("error" in r for r in before):
            probes_match = False
    if probes_match is False:
        rows, timing = [], dict(start_unix_ns=None, end_unix_ns=None, duration_s=None)
        (out / "requests.jsonl").touch(exist_ok=False)
    else:
        rows, timing = await stage("requests", jobs, args.concurrency)
        if probes and all("error" not in r for r in rows):
            after, _ = await stage("probes_after", probes, 1)
            probes_match = all("error" not in r for r in after) and agreement(after, before) == 1
    summary = summarize(config, rows, timing, probes_match, ref)
    report = json.dumps(summary, indent=2, allow_nan=False)
    with (out / "summary.json").open("x") as stream:
        print(report, file=stream)
    print(report)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="e.g. http://127.0.0.1:30000")
    parser.add_argument("--requests", required=True, help="private frozen JSONL by workload.py")
    parser.add_argument("--concurrency", required=True, type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--probes", type=int, default=0, help="serial pre/post probes for pilot only")
    parser.add_argument("--reference", help="prior same-workload result directory for agreement")
    parser.add_argument("--timeout", type=int, default=600, help="timeout per request in seconds")
    args = parser.parse_args()
    if min(args.timeout, args.concurrency) < 1 or args.probes < 0:
        parser.error("positive concurrency and timeout, nonnegative probe count required")
    if not asyncio.run(run(args))["valid"]:
        raise SystemExit("incomplete run or serial mismatch, inspect result JSONL")


if __name__ == "__main__":
    main()
