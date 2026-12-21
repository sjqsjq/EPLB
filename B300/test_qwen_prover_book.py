"""Offline tests for archived-input identity and reproducible regrouping."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

if __package__:
    from . import qwen_prover_book as exp
else:
    import qwen_prover_book as exp

run, workload, client = exp.run, exp.workload, exp.client


class Frozen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)/"switch.jsonl"
        self.dst = Path(tmp.name)/"prepared/prover_book.jsonl"
        self.rows = []
        for i,(phase,d) in enumerate(workload.scenario_order("switch", 8)):
            ids = [0, 1, 2, 3, 0, 4, 5, 3][i:i+1]
            self.rows.append(dict(index=i, phase=phase, domain=d, scenario="switch",
                count=8, input_len=1, output_len=1, recipe=workload.RECIPE,
                input_sha256=workload.digest(ids), input_ids=ids, source_start=i))
        self.reset_source()

    def reset_source(self):
        self.src.write_bytes(b"".join(workload.encode(r)+b"\n" for r in self.rows))
        self.src.with_suffix(".sha256").write_text(run.sha(self.src))
        self.expected = client.prepare(self.src)[1]["workload_sha256"]

    def freeze(self):
        return exp.freeze(self.src, self.dst, expected=self.expected, count=8, length=1)

    def test_order_and_repeats(self):
        info = self.freeze()
        self.assertEqual(info, self.freeze())
        self.assertEqual(info["unique_by_domain"], dict(prover=3, book=3))
        self.assertEqual(info["requests_by_domain"], dict(prover=4, book=4))
        self.assertEqual([json.loads(line)["source_start"] for line in self.dst.read_text().splitlines()],
                         [0,1,4,5,2,3,6,7])
        self.assertNotEqual(info["workload_sha256"], self.expected)
        self.assertEqual(info["workload_sha256"], client.prepare(self.dst)[1]["workload_sha256"])
        self.assertEqual(self.rows, [json.loads(line) for line in self.src.read_text().splitlines()])

    def test_no_overlap(self):
        self.rows[2].update(input_ids=[1], input_sha256=workload.digest([1]))
        self.reset_source()
        with self.assertRaisesRegex(ValueError, "both domains"):
            self.freeze()

    def test_pin_and_no_silent_overwrite(self):
        with self.assertRaisesRegex(ValueError, "archived"):
            exp.freeze(self.src, self.dst, expected="wrong", count=8, length=1)
        self.freeze()
        self.dst.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed stream"):
            self.freeze()
        self.assertEqual(self.dst.read_bytes(), b"changed")

    def test_invalid_phase(self):
        with self.assertRaises(ValueError):
            list(workload.scenario_order("prover_book", 7))

    def test_frozen_order_8192(self):
        self.assertEqual(list(workload.scenario_order("prover_book", 8192)),
                         [(0,"prover")]*4096 + [(1,"book")]*4096)
        self.assertEqual(exp.trial("aero").stream,"prover_book-8192-1024-1.jsonl")

    def test_mismatch_stops_before_static(self):
        root = self.src.parent
        ref = root/"private/q235-prefill-01"
        ref.mkdir(parents=True)
        config = {"model":"m"}
        data = dict(end=exp.time.time()+12000, config=config, code_sha="a")
        run.write(ref/"manifest.json", data)
        args = SimpleNamespace(root=root, session="q235-prover-book-01", until="x",
                               prepare_only=False, through="eplb")
        seen = []
        def finish(_, folder, job, __):
            seen.append(job.method)
            d = folder/"runs"/job.key
            d.mkdir(parents=True)
            run.write(d/"done.json",dict(method=job.method,workload_sha256="abc",code_sha="a",
                                        drain_gap_ms=0.2,requests_per_s=1))
        with patch.dict(exp.os.environ), patch.object(exp,"freeze",return_value=dict(workload_sha256="abc")), \
             patch.object(run,"check_pilot"),patch.object(run,"session",return_value=data), \
             patch.object(run,"deadline",return_value=data["end"]),patch.object(run,"event"), \
             patch.object(run,"run_one",side_effect=finish),patch.object(exp.pb,"verify_service"), \
             patch.object(exp.pb,"timings"),patch.object(exp.export,"read_run",side_effect=lambda p:(run.read(p),[],[])), \
             patch.object(exp.export,"compare",side_effect=lambda a,b:dict(matching_requests=8192 if a==b else 8144)):
            with self.assertRaisesRegex(ValueError,"Output mismatch"):
                exp.launch(args)
            self.assertEqual(seen,["identity","aero"])
            with self.assertRaisesRegex(ValueError,"Output mismatch"):
                exp.launch(args)
            self.assertEqual(seen,["identity","aero"])


if __name__ == "__main__":
    unittest.main()
