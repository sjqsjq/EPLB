"""CPU-only checks for pairing, integrity and privacy of exported results."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .client import summarize
    from .export import export
    from .workload import digest
else:
    from client import summarize
    from export import export
    from workload import digest


class TestExport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "report"

    def add(self, method, speed=2, changed=False, concurrency=2, block=1, suffix=""):
        path = self.root / "runs" / (method + suffix)
        path.mkdir(parents=True)
        rows = [dict(index=i, input_sha256=digest([i]), output_sha256=digest([i, changed and i == 0]),
                     output_tokens=1, first_chunk_tokens=1, ttft_ms=100, tpot_ms=None,
                     private="do_not_publish") for i in range(4)]
        for name, data in (("requests", rows), ("probes_before", rows[::2]), ("probes_after", rows[::2])):
            (path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in data))
        key = digest([[i, 0, "book", r["input_sha256"], 1] for i, r in enumerate(rows)])
        config = dict(scenario="book", probes=2, concurrency=concurrency, input_len=24, output_len=1,
                      count=4, unique_inputs=4, workload_sha256=key)
        summary = summarize(config, rows, dict(duration_s=4/speed), True)
        (path / "summary.json").write_text(json.dumps(summary))
        done = dict(method=method, suite="pilot", scenario="book", ep=8, block=block,
                    code_sha="a"*40, staging_mib=1024, elapsed_s=10,
                    audit=dict(active=True, warnings=["do_not_publish"]))
        (path / "done.json").write_text(json.dumps(done))
        return path

    def test_paired(self):
        self.add("identity")
        self.add("repeat", changed=True)
        self.add("aero", speed=3)
        self.add("eplb")
        self.add("aero", block=2, suffix="_b2")
        self.add("identity", concurrency=4, block=2, suffix="_b2")
        (self.root / "runs" / "unfinished").mkdir()
        self.assertEqual(export(self.root, self.out), (6, 4))
        for path in self.out.iterdir():
            self.assertNotIn("do_not_publish", path.read_text())
        with (self.out / "pairs.csv").open() as stream:
            pairs = {(r["method"], r["baseline"]): r for r in csv.DictReader(stream)}
        self.assertEqual(float(pairs["aero", "identity"]["throughput_gain_pct"]), 50)
        self.assertEqual(pairs["aero", "eplb"]["p95_tpot_reduction_pct"], "")
        self.assertEqual(float(pairs["repeat", "identity"]["agreement_pct"]), 75)
        self.assertEqual(pairs["repeat", "identity"]["probe_mismatches"], "1")

    def test_window_export(self):
        p = self.add("aero")
        done = json.loads((p/"done.json").read_text())
        done["audit"]["windows"] = 1
        (p/"done.json").write_text(json.dumps(done))
        (p/"server.log").write_text("private [AERO] window=1 samples=8 state=TRACK change=None "
                                    "headroom=0.02 steps=21 checks=40 swaps=9 worst_ratio=1.34\n")
        export(self.root, self.out)
        with (self.out/"windows.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["worst_padded_ratio"], "1.34")
        self.assertNotIn("private", (self.out/"windows.csv").read_text())

    def test_rejects_duplicates_and_bad_data(self):
        self.add("identity")
        p = self.add("identity", suffix="2")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            export(self.root, self.out)
        (p / "done.json").unlink()
        first = self.root / "runs/identity/requests.jsonl"
        first.write_text(first.read_text() + first.read_text())
        with self.assertRaises(ValueError):
            export(self.root, self.out)

    def test_rejects_free_text(self):
        self.add("do_not_publish")
        with self.assertRaises(ValueError):
            export(self.root, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
