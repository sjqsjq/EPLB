"""CPU-only full-length synthetic client files. No inference or external I/O."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import client, engine, qwen_prover_book_report as pb
    from .workload import digest
else:
    import client, engine, qwen_prover_book_report as pb
    from workload import digest


def live_log(method):
    if method == "identity":
        return ("server_args=ServerArgs(enable_eplb=False, enable_pb_oeplb=False, "
                "ep_num_redundant_experts=0, init_expert_location='trivial')\n"
                "The server is fired up and ready to roll!\n")
    if method == "static":
        return "init_expert_location from init_by_eplb\n"
    if method == "eplb":
        return "[EPLBManager] system started,\n[EPLBManager] rebalance end\n"
    messages = ["[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8",
                "planner work metric: fixed (mode=padded, alignment=128)",
                "[AERO] qwen audit passed",
                "[AERO] window=1 samples=5 state=TRACK change=None headroom=0.1 "
                "steps=8 checks=8 swaps=8 worst_ratio=1.45",
                "[PB-OEPLB] window#1: issued 8 swap(s)",
                "[PB-OEPLB] 8 swap(s) done (2.0ms) | total=8 | stage+commit host time"]
    return "".join(f"[2026 EP{i}] {msg}\n" for i in range(8) for msg in messages)


class ProverBookReportTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def add(self, method, overlap=False, changed=False, distinct=False, concurrency=128):
        job = pb.run.Trial("prefill",8,8192,1024,1,concurrency,1,"prover_book",method)
        path = self.root/"runs"/job.key
        path.mkdir(parents=True)
        (path/"server.log").write_text(live_log(method))
        done = dict(vars(job), audit=engine.audit(path/"server.log",method),
                    code_sha="c"*40, model_revision="a"*40, model_backend="deepep-fp8",
                    index_sha256="5"*64, staging_mib=4096, elapsed_s=180)
        (path/"done.json").write_text(json.dumps(done))
        rows, keys = [], []
        for i in range(8192):
            phase = i // 4096
            domain = ("prover", "book")[phase]
            inp = digest([i,distinct])
            keys.append([i, phase, domain, inp, 1])
            start = (i // 128) * 2 + phase
            if overlap and i == 4096:
                start = 63
            rows.append(dict(index=i, phase=phase, domain=domain, input_sha256=inp,
                             input_tokens=1024, output_sha256=digest([changed and i==4096]),
                             output_tokens=1, start_s=start, end_s=start+2,
                             ttft_ms=1000 if i < 4352 else 1050, tpot_ms=None,
                             first_chunk_tokens=1, private="not_for_upload"))
        cfg = dict(count=8192, scenario="prover_book", probes=0, concurrency=concurrency, input_len=1024,
                   output_len=1, unique_inputs=8192, workload_sha256=digest(keys))
        (path/"summary.json").write_text(json.dumps(client.summarize(cfg,rows,dict(duration_s=129))))
        (path/"requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_partial_then_complete(self):
        self.add("identity")
        self.add("aero")
        out = self.root/"two"
        self.assertEqual(pb.report(self.root,out), (2, 1))
        with (out/"summary.csv").open() as f:
            row = next(csv.DictReader(f))
            self.assertEqual(float(row["drain_gap_ms"]), 1000)
            self.assertAlmostEqual(float(row["requests_per_s"]), 8192/129)
        with (out/"segments.csv").open() as f:
            rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 12)
            self.assertEqual(int(rows[4]["first_request"]), 4097)
            self.assertEqual(int(rows[5]["first_request"]), 4353)
            self.assertEqual(float(rows[4]["requests_per_s"]), 64)
            self.assertEqual(float(rows[5]["p95_ttft_ms"]), 1050)
        self.add("static")
        self.add("eplb")
        self.assertEqual(pb.report(self.root,self.root/"all"), (4,6))
        for path in out.iterdir():
            self.assertNotIn("not_for_upload", path.read_text())
        with self.assertRaises(FileExistsError):
            pb.report(self.root,out)

    def test_reject_overlap_and_mismatched_inputs(self):
        self.add("identity")
        self.add("aero",overlap=True)
        with self.assertRaisesRegex(ValueError,"preceded"):
            pb.report(self.root,self.root/"bad")
        self.add("static",distinct=True)
        (self.root/"runs/prefill-prover_book-01-aero/done.json").unlink()
        with self.assertRaisesRegex(ValueError,"mismatch"):
            pb.report(self.root,self.root/"bad")

    def test_mismatched_outputs_preserve_diagnostics(self):
        self.add("identity")
        self.add("aero",changed=True)
        with self.assertRaisesRegex(ValueError,"Output mismatch"):
            pb.report(self.root,self.root/"bad")
        self.assertIn("8191", (self.root/"bad/pairs.csv").read_text())

    def test_extended_concurrency_preserves_128_row_alignment(self):
        if __package__:
            from . import qwen_prover_book_tail as tail
        else:
            import qwen_prover_book_tail as tail
        for name in pb.METHODS:
            self.add(name, concurrency=256)
        with self.assertRaisesRegex(ValueError, "EP8"):
            pb.report(self.root, self.root/"wrong")
        out = self.root/"reported"
        self.assertEqual(pb.report(self.root, out, concurrency=256), (4, 6))
        self.assertIn("concurrency 256", (out/"provenance.md").read_text())
        with (out/"summary.csv").open() as f:
            rows = {r["method"]: r for r in csv.DictReader(f)}
        self.assertEqual(rows["aero"]["alignment"], "128")
        self.assertEqual(rows["aero"]["concurrency"], "256")
        self.assertEqual(len(tail.summarize(self.root, out, concurrency=256)), 12)
