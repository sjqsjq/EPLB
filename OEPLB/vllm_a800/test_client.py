"""Run with python3 -m unittest discover -s OEPLB/vllm_a800 -p test_client.py."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

try:
    from . import client
except ImportError:
    import client


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode("utf-8"))


def args(*extra):
    return client.parse_args(["--tokenizer", "offline", "--out", "unused",
                              "--requests", "6", "--input-len", "8",
                              "--output-len", "3", *extra])


async def sse(ids, done=True, bad_usage=False):
    yield b": ping\n"
    yield b"\n"
    def event(choices, usage=None):
        return b"data: " + client.encode(dict(choices=choices, usage=usage)) + b"\n"

    yield event([dict(index=0, token_ids=[], text="")])
    for i, tok in enumerate(ids):
        yield event([dict(index=0, token_ids=[tok], text="",
                          finish_reason="length" if i + 1 == len(ids) else None)])
    yield event([], dict(prompt_tokens=8, completion_tokens=len(ids) + int(bad_usage)))
    if done:
        yield b"data: [DONE]\n"


class Inputs(unittest.TestCase):
    def test_fixed_length_chat_preserves_single_delimiters(self):
        start = "<|im_start|>system\ntest<|im_end|>\n<|im_start|>user\n"
        end = "<|im_end|>\n<|im_start|>assistant\n"
        text = start + "DEMO" * 20 + "ANSWER" + end
        ids = list(text.encode())
        for length in (len(ids) - 30, len(ids) + 10, 0):
            resized, _ = client.resize_prompt(Tokenizer(), text, ids, length)
            prompt = bytes(resized).decode()
            self.assertEqual(len(resized), length or len(ids))
            self.assertTrue(prompt.startswith(start))
            self.assertTrue(prompt.endswith("ANSWER" + end))
            self.assertEqual(prompt.count("<|im_start|>"), 3)
        with self.assertRaisesRegex(ValueError, "no room"):
            client.resize_prompt(Tokenizer(), text, ids, 8)

    def test_fixed_lengths_and_domain_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / name for name in ("a.jsonl", "b.jsonl")]
            a.write_text('{"prompt":"a"}\n' * 4)
            b.write_text('{"text":"book sentence"}\n' * 2)
            opt = args("--workload", "switch", "--data", str(a), "--data", str(b),
                       "--segment-size", "2")
            jobs = client.prepare(opt, Tokenizer())
            self.assertEqual([j[0]["domain"] for j in jobs], [0, 0, 1, 1, 0, 0])
            self.assertEqual(json.loads(jobs[0][1])["prompt"], [97] * 8)
            self.assertEqual(json.loads(jobs[2][1])["prompt"], list(b"book sen"))
            opt.requests = 7
            with self.assertRaisesRegex(ValueError, "insufficient"):
                client.prepare(opt, Tokenizer())

    def test_real_length_and_reproducible_payload(self):
        opt = args("--input-len", "0")
        jobs = client.prepare(opt, Tokenizer())
        self.assertEqual(jobs, client.prepare(opt, Tokenizer()))
        meta, body = jobs[0]
        self.assertEqual(meta["source_tokens"], meta["input_tokens"])
        self.assertEqual(json.loads(body)["temperature"], 0)
        self.assertTrue(json.loads(body)["ignore_eos"])
        self.assertTrue(json.loads(body)["return_token_ids"])
        self.assertEqual(json.loads(body)["stream_interval"], 1)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            client.main(["--tokenizer", "x", "--out", folder])

    def test_uncovered_switch_rejected(self):
        with self.assertRaisesRegex(ValueError, "cover"):
            client.prepare(args("--workload", "switch", "--segment-size", "6"), Tokenizer())


class Streams(unittest.IsolatedAsyncioTestCase):
    async def test_echo_once_and_merged_first_chunk(self):
        async def stream():
            for i, delta in enumerate(([0, 1], [2])):
                choice = dict(index=0, text="", token_ids=delta,
                              prompt_token_ids=[12, 13] if i == 0 else None,
                              finish_reason="length" if i == 1 else None)
                yield b"data: " + client.encode(dict(choices=[choice]))
            yield b'data: {"choices": [], "usage":{"prompt_tokens":2,"completion_tokens":3}}'
            yield b"data: [DONE]"

        meta = dict(input_tokens=2, input_sha256=client.digest([12, 13]))
        row = await client.read_stream(stream(), meta, 3, 1, iter([2, 3, 4]).__next__)
        self.assertEqual(row["ttft_ms"], 1000)
        self.assertEqual(row["output_tokens"], 3)
        self.assertEqual(row["first_chunk_tokens"], 2)
        self.assertIsNone(row["tpot_ms"])
        opt = args("--requests", "2")
        report = client.summarize(opt, [(meta, None)] * 2,
                                  [row, dict(row, first_chunk_tokens=1, tpot_ms=3.0)], 1)
        self.assertTrue(report["valid"])
        self.assertEqual(report["merged_first_chunks"], 1)
        self.assertIsNone(report["mean_tpot_ms"])
        self.assertEqual(report["output_tokens_per_s"], 6)
        with self.assertRaisesRegex(ValueError, "changed prompt"):
            await client.read_stream(stream(), dict(meta, input_sha256="bad"), 3, 1)

    async def test_ttft_tpot_do_not_time_usage(self):
        clock = iter([2, 3, 4, 7, 10]).__next__
        meta = dict(input_tokens=8)
        row = await client.read_stream(sse([0, 12, 13]), meta, 3, 1, clock)
        self.assertEqual(row["ttft_ms"], 2000)
        self.assertEqual(row["tpot_ms"], 2000)
        self.assertEqual(row["output_sha256"], client.digest([0, 12, 13]))

    async def test_single_output_has_no_tpot(self):
        result = await client.read_stream(sse([100]), {"input_tokens": 8}, 1, 0)
        self.assertIsNone(result["tpot_ms"])

    async def test_invalid_response(self):
        for response in [sse([1, 2, 3], done=False), sse([4]), sse([1, 2, 3], bad_usage=True)]:
            with self.assertRaises(ValueError):
                await client.read_stream(response, {"input_tokens": 8}, 3, 0)

    async def test_session_and_failed_run(self):
        opt = args("--concurrency", "1")
        jobs = client.prepare(opt, Tokenizer())
        response = AsyncMock()
        response.status = 200
        def post(url, data, allow_redirects):
            self.assertEqual(url, "http://127.0.0.1:8000/v1/completions")
            response.content = sse([1, 3, 5])
            return response
        response.__aenter__.return_value = response
        with patch.object(client.aiohttp.ClientSession, "post", side_effect=post):
            results, _ = await client.measure(opt, jobs)
            summary = client.summarize(opt, jobs, results, 2)
            self.assertEqual(summary["requests_per_s"], 3)
            self.assertEqual(summary["output_tokens_per_s"], 9)
            self.assertTrue(summary["valid"])
            response.status = 503
            results, duration = await client.measure(opt, jobs)
            fail = client.summarize(opt, jobs, results, duration)
            self.assertEqual(fail["errors"], 1)
            self.assertEqual(fail["unsubmitted"], 5)
            self.assertFalse(fail["valid"])
            self.assertIsNone(fail["output_tokens_per_s"])
            self.assertIsNone(fail["outputs_sha256"])
