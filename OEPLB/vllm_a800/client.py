"""Closed-loop, fixed-output vLLM benchmark. Requires aiohttp and local transformers.

Prompt preparation and file I/O are outside the timer. The run includes the
first HTTP dispatch through the last stream's [DONE]. TTFT uses the first
nonempty token-ID delta and TPOT uses (last - first)/(output_tokens - 1).
If the first delta contains multiple tokens, TTFT is the observed arrival
time and TPOT is unavailable for that request and the run as a whole.
Compare hashes only for matched runs. A failed or incomplete run has no rates.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import aiohttp


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def read_prompts(path):
    # Restore archived output-length variants before timing the request stream.
    if not Path(path).exists():
        root = Path(__file__).resolve().parents[1]
        if Path(path).resolve().is_relative_to(root / "benchmarks"):
            import subprocess
            import sys
            subprocess.run([sys.executable, str(root / "scripts/restore_grid.py"), str(path)],
                           check=True, stdout=subprocess.DEVNULL)
    with open(path, encoding="utf-8") as source:
        for n, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                row = next((row.get(k) for k in ("prompt", "text", "question")
                            if isinstance(row.get(k), str) and row[k].strip()), None)
            if not isinstance(row, str) or not row.strip():
                raise ValueError(f"{path}:{n}: missing prompt, text or question")
            yield row


def synthetic(domain, seed):
    rng = random.Random(seed)
    while True:
        a, b = rng.randrange(100000), rng.randrange(100000)
        if domain == 0:
            yield (f"Exercise {a}. Prove in Lean 4 that addition is commutative.\n"
                   f"import Mathlib\ntheorem sum_{b} (x y : Nat) : x + y = y + x := by\n")
        else:
            yield (f"Chapter {a}. The bell rang at the old harbor. The ship numbered {b} "
                   "had arrived before dawn. Write the next scene from the captain's perspective.\n")


def resize_prompt(tokenizer, text, ids, length):
    """Never duplicate Qwen system and assistant markers just to reach a target."""
    if not length or length == len(ids):
        return ids, "original"
    user = "<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n"
    if user in text and text.endswith(suffix):
        prefix, body = text[:-len(suffix)].split(user, 1)
        start, middle, end = [tokenizer.encode(part, add_special_tokens=False)
                              for part in (prefix + user, body, suffix)]
        target = length - len(start) - len(end)
        if target < 1 or not middle:
            raise ValueError("no room for chat content; increase --input-len or use 0")
        # Preserve the last user instruction in both bundled datasets.
        if target < len(middle):
            keep = min(32, max(1, target // 4))
            body_ids = middle[:target - keep] + middle[-keep:]
        else:
            body_ids = (middle * math.ceil(target / len(middle)))[-target:]
        return start + body_ids + end, "chat_crop" if target < len(middle) else "chat_cycle"
    return (ids * math.ceil(length / len(ids)))[:length], "crop" if length < len(ids) else "cycle"


def prepare(args, tokenizer):
    """Keep source order and round-robin contiguous segments without a phase barrier."""
    if args.data:
        streams = [read_prompts(p) for p in args.data]
        names = [Path(p).name for p in args.data]
    else:
        names = ["synthetic_math", "synthetic_story"][:1 if args.workload == "single" else 2]
        streams = [synthetic(i, args.seed + i) for i in range(len(names))]
    if args.workload == "single" and len(streams) != 1:
        raise ValueError("single uses one data source")
    if args.workload == "switch" and len(streams) < 2:
        raise ValueError("switch requires at least two data sources")
    if args.workload == "single":
        segment_size = args.requests
    else:
        segment_size = args.segment_size or max(1, args.requests // max(4, len(streams)))
        if (len(streams) - 1) * segment_size >= args.requests:
            raise ValueError("too few requests to cover every requested domain")
    jobs = []
    for index in range(args.requests):
        phase = index // segment_size
        domain = phase % len(streams)
        try:
            text = next(streams[domain])
        except StopIteration as exc:
            raise ValueError(f"insufficient rows in {names[domain]} for request {index}") from exc
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"empty input at request {index}")
        n = len(ids)
        length = args.input_len or n
        ids, adjustment = resize_prompt(tokenizer, text, ids, length)
        payload = dict(model=args.model, prompt=ids, add_special_tokens=False,
                       temperature=0, max_tokens=args.output_len, ignore_eos=True,
                       stream=True, stream_interval=1, stream_options={"include_usage": True},
                       return_token_ids=True)
        meta = dict(index=index, phase=phase, domain=domain, source=names[domain],
                    source_tokens=n, input_tokens=length, input_adjustment=adjustment,
                    input_sha256=digest(ids))
        jobs.append((meta, encode(payload)))
    return jobs


async def read_stream(lines, meta, output_len, sent, clock=time.perf_counter):
    first = last = usage = finish = None
    first_chunk = 0
    ids = []
    async for line in lines:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("expected vLLM SSE data")
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        now = clock()
        event = json.loads(raw)
        if "error" in event:
            raise ValueError("vLLM returned a streaming error")
        if event.get("usage") is not None:
            usage = event["usage"]
        choices = event.get("choices", [])
        if not choices:
            continue
        if len(choices) != 1 or choices[0].get("index") != 0 or finish is not None:
            raise ValueError("unexpected completion choice")
        choice = choices[0]
        prompt_ids = choice.get("prompt_token_ids")
        if prompt_ids is not None and digest(prompt_ids) != meta["input_sha256"]:
            raise ValueError("server changed prompt token IDs")
        delta = choice.get("token_ids")
        if not isinstance(delta, list) or any(type(i) is not int or i < 0 for i in delta):
            raise ValueError("expected token_ids from vLLM return_token_ids")
        if delta:
            if first is None:
                # vLLM's RequestOutputCollector may merge deltas under load,
                # even with stream_interval=1. Do not invent token timestamps.
                first_chunk = len(delta)
                first = now
            last = now
            ids.extend(delta)
        finish = choice.get("finish_reason")
    else:
        raise ValueError("stream ended before [DONE]")
    if not usage or usage["prompt_tokens"] != meta["input_tokens"]:
        raise ValueError("missing usage or wrong prompt length")
    if len(ids) != output_len or usage["completion_tokens"] != output_len or finish != "length":
        raise ValueError(f"unexpected output length {len(ids)} or stop reason {finish}")
    return dict(output_sha256=digest(ids), output_tokens=len(ids), first_chunk_tokens=first_chunk,
                ttft_ms=(first - sent) * 1000,
                tpot_ms=(last - first) * 1000 / (len(ids) - 1)
                if first_chunk == 1 and len(ids) > 1 else None)


async def measure(args, jobs):
    url = args.base_url.rstrip("/") + "/completions"
    headers = {"Content-Type": "application/json"}
    if os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    results = []
    queue = iter(jobs)
    failed = False

    async def worker():
        nonlocal failed
        while not failed:
            item = next(queue, None)
            if item is None:
                break
            meta, body = item
            sent = time.perf_counter()
            result = dict(meta, start_s=sent - start)
            try:
                async with session.post(url, data=body, allow_redirects=False) as resp:
                    if resp.status != 200:
                        raise ValueError(f"HTTP {resp.status} from /completions")
                    result.update(await read_stream(resp.content, meta, args.output_len, sent))
            except Exception as exc:
                failed = True  # retain in-flight samples but stop submitting new requests
                result["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            result["end_s"] = time.perf_counter() - start
            results.append(result)

    workers = min(args.requests, args.concurrency)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=workers), headers=headers,
        timeout=aiohttp.ClientTimeout(total=args.timeout),
    ) as session:
        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(workers)))
        duration = time.perf_counter() - start
    return sorted(results, key=lambda r: r["index"]), duration


def summarize(args, jobs, results, duration):
    ok = [r for r in results if "error" not in r]
    valid = len(ok) == len(results) == args.requests
    summary = dict(valid=valid, config=vars(args), requests=args.requests, completed=len(ok),
                   merged_first_chunks=sum(r["first_chunk_tokens"] > 1 for r in ok),
                   errors=len(results) - len(ok), unsubmitted=args.requests - len(results),
                   duration_s=duration, workload_sha256=digest([x["input_sha256"] for x, _ in jobs]),
                   outputs_sha256=digest([r["output_sha256"] for r in ok]) if valid else None,
                   requests_per_s=len(ok) / duration if valid else None,
                   output_tokens_per_s=sum(r["output_tokens"] for r in ok) / duration if valid else None)
    for metric in ("ttft_ms", "tpot_ms"):
        usable = valid and all(r[metric] is not None for r in ok)
        values = sorted(r[metric] for r in ok) if usable else []
        summary["mean_" + metric] = statistics.mean(values) if values else None
        summary["p95_" + metric] = values[math.ceil(.95 * len(values)) - 1] if values else None
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="aero", help="vLLM served model name")
    parser.add_argument("--tokenizer", required=True, help="local model directory")
    parser.add_argument("--workload", choices=["single", "switch"], default="single")
    parser.add_argument("--requests", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--input-len", type=int, default=512,
                        help="truncate or cycle token IDs to length, 0 preserves original")
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42, help="synthetic prompt seed")
    parser.add_argument("--data", action="append", default=[],
                        help="ordered JSONL per domain, synthetic domains if omitted")
    parser.add_argument("--segment-size", type=int, help="requests per domain before switching")
    parser.add_argument("--timeout", type=int, default=600, help="per request, seconds")
    parser.add_argument("--out", required=True, help="new run directory")
    args = parser.parse_args(argv)
    if (min(args.requests, args.concurrency, args.output_len, args.timeout) < 1
            or args.input_len < 0 or (args.segment_size is not None and args.segment_size < 1)):
        parser.error("positive counts required, except --input-len 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True,
                                               trust_remote_code=False)
    jobs = prepare(args, tokenizer)
    results, duration = asyncio.run(measure(args, jobs))
    with (out / "requests.jsonl").open("x", encoding="utf-8") as file:
        for row in results:
            print(json.dumps(row), file=file)
    summary = summarize(args, jobs, results, duration)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(report + "\n")
    print(report)
    if not summary["valid"]:
        raise SystemExit("invalid run, inspect requests.jsonl")


if __name__ == "__main__":
    main()
