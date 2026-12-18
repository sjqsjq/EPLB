"""CPU-only tests for the B300 workload generator and native SGLang client."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import client, workload
else:
    import client
    import workload


class FakeTokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))


def frame(ids, count, finish=None):
    return b"data: " + workload.encode({
        "output_ids": ids,
        "meta_info": dict(completion_tokens=count, prompt_tokens=128,
                          finish_reason={"type": finish} if finish else None),
    }) + b"\n"


async def sse(*items):
    for item in items:
        yield item


END = b"data: [DONE]\n"


class TestStream(unittest.IsolatedAsyncioTestCase):
    async def test_cumulative_and_delta(self):
        for chunk in ([3, 4, 5], [4, 5]):
            data = sse(b"\n", frame([3], 1), frame(chunk, 3, "length"), END)
            result = await client.read_stream(data, 128, 3, 0, iter([0.25, 1.25]).__next__)
            self.assertEqual(result["output_sha256"], workload.digest([3, 4, 5]))
            self.assertEqual(result["ttft_ms"], 250)
            self.assertEqual(result["tpot_ms"], 500)

    async def test_short_output_or_merged_first_chunk(self):
        for ids in ([3], [3, 4]):
            data = sse(frame(ids, len(ids), "length"), END)
            row = await client.read_stream(data, 128, len(ids), 0)
            self.assertIsNone(row["tpot_ms"])
            self.assertEqual(row["first_chunk_tokens"], len(ids))

    async def test_early_or_malformed(self):
        for data in [
            sse(frame([3], 1, "length"), END),
            sse(frame([3, 4], 2, "abort"), END),
            sse(frame([3, 4], 2, "length")),
            sse(frame([3], 1), frame([2, 4], 2, "length"), END),
            sse(frame([3, 4], 2, "length"), b"data: {}", END),
            sse(b'data: {"error":"bad request"}', END),
        ]:
            with self.assertRaises(client.StreamError):
                await client.read_stream(data, 128, 2, 0)


class TestWorkload(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for domain, name in workload.SOURCES.items():
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            with path.open("w") as stream:
                for i in range(3):
                    content = f"{domain} sample {i}"
                    text = ("<|im_start|>user\n" + content + "\n\n" + workload.INSTRUCTIONS[domain]
                            + "<|im_end|>\n<|im_start|>assistant\n")
                    print(json.dumps({"prompt": text}), file=stream)
        self.file = self.root / "inputs.jsonl"
        self.info = workload.build(FakeTokenizer(), "switch", 8, 128, 2, self.file, self.root)

    def test_target_chat_template_and_fixed_length(self):
        class Native(FakeTokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                assert tokenize is False and add_generation_prompt
                assert [m["role"] for m in messages] == ["system", "user"]
                assert messages[0]["content"] == "Example"
                return ("<BOS>Example<USER>" + messages[1]["content"]
                        + "<ASSISTANT><think>\n")

        for domain, filename in workload.SOURCES.items():
            path = self.root / filename
            data = [json.loads(line) for line in path.read_text().splitlines()]
            for row in data:
                row["prompt"] = "<|im_start|>system\nExample<|im_end|>\n" + row["prompt"]
            path.write_text("".join(json.dumps(r) + "\n" for r in data))
            ids, *_ = next(workload.packed_inputs(domain, Native(), 128, self.root))
            text = "".join(map(chr, ids))
            self.assertEqual(len(ids), 128)
            self.assertTrue(text.startswith("<BOS>Example<USER>" + domain + " sample 0"))
            self.assertTrue(text.endswith(workload.INSTRUCTIONS[domain] + "<ASSISTANT><think>\n"))
            self.assertNotIn("<|im_", text)
            self.assertNotIn("AERO_BODY", text)

    def test_broken_template_cannot_fall_back(self):
        class Broken(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return "template lost the user input"

        with self.assertRaisesRegex(ValueError, "target chat template"):
            next(workload.packed_inputs("prover", Broken(), 128, self.root))

    def test_stream_integrity(self):
        jobs, config = client.prepare(self.file)
        self.assertEqual(config["unique_inputs"], self.info["unique_inputs"])
        self.assertEqual([m["domain"] for m, _ in jobs], ["prover", "prover", "book", "book"] * 2)
        for _, data in jobs:
            body = json.loads(data)
            self.assertTrue(body["sampling_params"]["ignore_eos"])
            self.assertEqual(len(body["input_ids"]), 128)
            self.assertEqual("".join(map(chr, body["input_ids"])).count("<|im_start|>user"), 1)
        clone = self.root / "identical.jsonl"
        workload.build(FakeTokenizer(), "switch", 8, 128, 2, clone, self.root)
        self.assertEqual(self.file.read_bytes(), clone.read_bytes())
        with self.assertRaises(FileExistsError):
            workload.build(FakeTokenizer(), "switch", 8, 128, 2, clone, self.root)
        with self.assertRaises(ValueError):
            list(workload.scenario_order("switch", 3))
        lines = self.file.read_text().splitlines()
        self.file.write_text("\n".join(lines[:-1]))
        with self.assertRaises(ValueError):
            client.prepare(self.file)
        packet = json.loads(lines[0])
        packet["input_ids"][0] += 1
        self.file.write_text("\n".join([json.dumps(packet)] + lines[1:]))
        with self.assertRaises(ValueError):
            client.prepare(self.file)

    async def test_client_and_reference(self):
        args = SimpleNamespace(requests=self.file, url="http://localhost", out=self.root / "trial",
                               concurrency=4, timeout=30, probes=2, reference=None)
        stages = []

        async def mocked(url, jobs, concurrency, output_len, timeout):
            self.assertEqual(url, "http://localhost/generate")
            stages.append((len(jobs), concurrency))
            results = [dict(meta, output_sha256=workload.digest([meta["index"]]),
                            output_tokens=output_len, first_chunk_tokens=1, tpot_ms=2, ttft_ms=6)
                       for meta, _ in jobs]
            if args.out.name == "changed" and concurrency == 4:
                results[1]["output_sha256"] = workload.digest([10])
            if args.out.name == "diverge" and len(stages) % 3 == 0:
                results[0]["output_sha256"] = workload.digest([11])
            if args.out.name == "broken":
                results = [dict(results[0], error="HTTP 503")]
            return results, dict(duration_s=2, start_unix_ns=1000, end_unix_ns=2000001000)

        with patch.object(client, "measure", mocked), contextlib.redirect_stdout(io.StringIO()):
            result = await client.run(args)
            self.assertTrue(result["valid"])
            self.assertEqual(result["requests_per_s"], 4)
            self.assertEqual(result["output_tokens_per_s"], 8)
            self.assertEqual(stages, [(2, 1), (8, 4), (2, 1)])
            self.assertTrue(result["probes_match"])
            self.assertNotIn("input_ids", (args.out / "requests.jsonl").read_text())
            args.reference = args.out
            args.out = self.root / "changed"
            result = await client.run(args)
            self.assertEqual(result["reference_match_rate"], 7 / 8)
            args.out = self.root / "diverge"
            result = await client.run(args)
            self.assertFalse(result["valid"])
            self.assertIsNone(result["requests_per_s"])
            args.out = self.root / "broken"
            result = await client.run(args)
            self.assertFalse(result["valid"])
            self.assertEqual(result["unsubmitted"], 8)
            self.assertIsNone(result["output_tokens_per_s"])


if __name__ == "__main__":
    unittest.main()
