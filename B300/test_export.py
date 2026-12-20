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
    model = dict(model_id="q235", model_revision="c"*40, index_sha256="1"*64,
                 model_backend="deepep-fp8")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "report"

    def add(self, method, speed=2, changed=False, concurrency=2, block=1, suffix="", **metadata):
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
        done.update(metadata)
        (path / "done.json").write_text(json.dumps(done))
        return path

    def test_preserve_formal_policy_noop(self):
        self.add("identity", suite="prefill")
        d = self.add("aero", suite="prefill", speed=1)
        done = json.loads((d/"done.json").read_text())
        done["audit"].update(migration_outcome="policy_noop", windows=1, sampled_forwards=4,
                             planned_pairs=0, issued_pairs=0, committed_pairs=0, staging_skips=0)
        (d/"done.json").write_text(json.dumps(done))
        (d/"server.log").write_text("[AERO] window=1 samples=4 state=QUIET change=None "
                                    "headroom=0 steps=0 checks=0 swaps=0 worst_ratio=1.0\n")
        self.assertEqual(export(self.root, self.out), (2, 1))
        self.assertIn("policy_noop", (self.out/"summary.csv").read_text())
        self.assertIn("主动未迁移", (self.out/"review.md").read_text())
        done["audit"]["staging_skips"] = 1
        (d/"done.json").write_text(json.dumps(done))
        with self.assertRaises(ValueError):
            export(self.root, self.out)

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
        self.assertEqual(pairs["repeat", "identity"]["model_id"], "legacy")
        self.assertIn("尚无可汇总的正式配对", (self.out/"review.md").read_text())

    def test_model_identity_and_revision_separate(self):
        self.add("identity", suite="coverage", **self.model)
        for key, value in (("model_id", "v3"), ("model_revision", "d"*40),
                           ("index_sha256", "2"*64),
                           ("code_sha", "b"*40), ("staging_mib", 4096)):
            changed = {**self.model, key: value}
            self.add("aero", suffix=key, suite="coverage", **changed)
        self.add("aero", suffix="_old", suite="coverage")
        self.assertEqual(export(self.root, self.out), (7, 0))
        self.add("aero", suite="coverage", **self.model)
        self.assertEqual(export(self.root, self.out), (8, 1))
        with (self.out/"pairs.csv").open() as stream:
            pair = next(csv.DictReader(stream))
            self.assertEqual({k: pair[k] for k in self.model}, self.model)

    def test_missing_or_invalid_provenance(self):
        p = self.add("aero")
        done = json.loads((p/"done.json").read_text())
        for fields in (dict(model_id="v3"), {**self.model, "model_revision": "private"},
                       {**self.model, "model_id": "unknown"}, {**self.model, "index_sha256": ""},
                       {**self.model, "model_backend": "private"}):
            (p/"done.json").write_text(json.dumps({**done, **fields}))
            with self.assertRaises(ValueError):
                export(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_excludes_stock_baselines_and_non_campaign_models(self):
        p = self.add("identity", **self.model)
        done = json.loads((p/"done.json").read_text())
        for alias in ("v41flash", "glm53", "r1", "q30", "q57"):
            with self.subTest(alias=alias):
                (p/"done.json").write_text(json.dumps({**done, "model_id": alias}))
                with self.assertRaises(ValueError):
                    export(self.root, self.out)
        (p/"done.json").write_text(json.dumps({**done, "model_backend": "triton-bf16"}))
        with self.assertRaises(ValueError):
            export(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_summary_keeps_losses_and_partial_blocks(self):
        for b, speed in enumerate((1, 2, 3, 8), start=1):
            self.add("aero", speed=speed, block=b, suffix=str(b), suite="confirm", **self.model)
            if b < 4:
                self.add("identity", block=b, suffix=str(b), suite="confirm", **self.model)
        self.assertEqual(export(self.root, self.out), (7, 3))
        report = (self.out/"review.md").read_text()
        self.assertIn("| aero / identity | 3 | -50.00% | +0.00% | +50.00% |", report)
        self.assertIn(self.model["model_revision"], report)

    def test_pairwise_without_repeated_baseline(self):
        for m in ("aero", "eplb", "static", "identity", "repeat"):
            self.add(m, suite="static", **self.model)
        self.assertEqual(export(self.root, self.out), (5, 7))
        with (self.out/"pairs.csv").open() as stream:
            pairs = [(r["method"], r["baseline"]) for r in csv.DictReader(stream)]
        self.assertIn(("eplb", "static"), pairs)
        self.assertEqual([p for p in pairs if "repeat" in p], [("repeat", "identity")])

    def test_window_export(self):
        p = self.add("aero", **self.model)
        done = json.loads((p/"done.json").read_text())
        done["audit"]["windows"] = 1
        (p/"done.json").write_text(json.dumps(done))
        (p/"server.log").write_text("private [AERO] window=1 samples=8 state=TRACK change=None "
                                    "headroom=0.02 steps=21 checks=40 swaps=9 worst_ratio=1.34\n")
        export(self.root, self.out)
        with (self.out/"windows.csv").open() as f:
            window = next(csv.DictReader(f))
            self.assertEqual(window["worst_padded_ratio"], "1.34")
            self.assertEqual(window["model_id"], "q235")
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
