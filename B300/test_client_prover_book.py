"""Offline tests for the explicit Prover-to-BookCorpus drain boundary."""
import asyncio
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import client
else:
    import client


def jobs():
    return [(dict(index=i, phase=i//3, domain="prover" if i<3 else "book",
                  input_tokens=1, input_sha256=client.digest([i])), i) for i in range(6)]


class ClientBarrier(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, scenario, fail=False):
        submitted, done, opened = [], [], []
        slow = asyncio.Event()
        first_drained = asyncio.Event()

        @contextlib.asynccontextmanager
        async def post(url, data, allow_redirects):
            submitted.append(data)
            if fail and data == 0:
                await slow.wait()

            async def stream():
                if data == 0:
                    await slow.wait()
                if data == 2:
                    first_drained.set()
                yield b"data: " + client.encode(dict(output_ids=[data], meta_info=dict(
                    prompt_tokens=1, completion_tokens=1, finish_reason={"type":"length"})))
                yield b"data: [DONE]"

            try:
                yield SimpleNamespace(status=503 if fail and data==0 else 200, content=stream())
            finally:
                done.append(data)

        @contextlib.asynccontextmanager
        async def session(**kwargs):
            opened.append((list(submitted), sorted(done)))
            yield SimpleNamespace(post=post)

        transport = SimpleNamespace(ClientSession=session, TCPConnector=lambda **k: None,
                                    ClientTimeout=lambda **k: None)
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, aiohttp=transport):
            config = dict(scenario=scenario, count=6, output_len=1)
            args = SimpleNamespace(requests="unused", concurrency=2, timeout=4, probes=0,
                                   url="http://test", reference=None, out=d)
            with patch.object(client, "prepare", return_value=(jobs(),config)), \
                    contextlib.redirect_stdout(io.StringIO()):
                task = asyncio.create_task(client.run(args))
                try:
                    await asyncio.wait_for(first_drained.wait(),1)
                    await asyncio.sleep(0)
                    if scenario == "prover_book":
                        self.assertEqual(submitted,[0,1,2])
                        self.assertEqual(done,[1,2])
                    else:
                        self.assertIn(3,submitted)
                finally:
                    slow.set()
                summary = await asyncio.wait_for(task,1)
            rows = [json.loads(line) for line in (Path(d)/"requests.jsonl").read_text().splitlines()]
        self.assertEqual(opened, [([], []), ([0,1,2], [0,1,2])]
                         if scenario=="prover_book" and not fail else [([], [])])
        return submitted, rows, summary

    async def test_single_clock_includes_drain(self):
        submitted, rows, summary = await self.exercise("prover_book")
        self.assertEqual(submitted,list(range(6)))
        self.assertTrue(summary["valid"])
        self.assertGreaterEqual(min(r["start_s"] for r in rows[3:]),max(r["end_s"] for r in rows[:3]))
        self.assertGreaterEqual(summary["duration_s"],max(r["end_s"] for r in rows))
        self.assertEqual(summary["requests_per_s"],6/summary["duration_s"])

    async def test_failure_blocks_book(self):
        submitted, rows, summary = await self.exercise("prover_book",fail=True)
        self.assertEqual(submitted,[0,1,2])
        self.assertFalse(summary["valid"])
        self.assertEqual(summary["errors"],1)
        self.assertEqual(summary["unsubmitted"],3)

    async def test_switch_stays_continuous(self):
        _,rows,summary = await self.exercise("switch")
        self.assertTrue(summary["valid"])
        self.assertLess(rows[3]["start_s"],rows[0]["end_s"])

    async def test_reject_interleaving(self):
        altered=jobs()
        altered[4][0]["domain"]="prover"
        with patch.dict(sys.modules,aiohttp=SimpleNamespace()):
            with self.assertRaisesRegex(ValueError,"Prover segment"):
                await client.measure("unused", altered, 3, 1, 1, scenario="prover_book")
