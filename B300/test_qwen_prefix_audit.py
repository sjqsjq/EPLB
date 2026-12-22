import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import qwen_prefix_audit as w
else:
    import qwen_prefix_audit as w


class PrefixTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.keys=[[i,i//4096,"book" if i>=4096 else "prover",w.digest([i]),1] for i in range(8192)]
        p=patch.object(w,"FROZEN",w.digest(self.keys))
        p.start()
        self.addCleanup(p.stop)

    def trial(self, method="identity", *, audit=False, bad=False):
        name=("q235-prover-book-128-ipc-audit" if audit else
              "q235-prover-book-128-ipc-off" if method=="aero" else "q235-prover-book-01")
        folder=self.root/name
        d=folder/"runs"/("prefill-prover_book-01-"+method)
        d.mkdir(parents=True)
        if method=="aero":
            (folder/"variant.json").write_text(json.dumps(dict(flags={"AERO_VERIFY_MIGRATION_BYTES":str(int(audit))},
                                                          concurrency=128,patch_sha256="f"*64)))
        header=dict(count=8192,scenario="prover_book",input_len=1024,output_len=1,concurrency=128)
        report=dict(header, method=method,block=1,ep=8,suite="prefill",model_id="q235",model_revision="b"*40,
                    model_backend="deepep-fp8",index_sha256="b"*64,code_sha="c"*40,staging_mib=4096,
                    audit=dict(active=True,migration_outcome="committed",staging_skips=0,
                               issued_pairs=32,committed_pairs=32,issued_plans=1,commits=1))
        (d/"done.json").write_text(json.dumps(report))
        outputs=[]
        with (d/"requests.jsonl").open("w") as f:
            for i,phase,dom,sha,_ in self.keys:
                start=(i//128)*2+phase+0.125
                outputs.append("b"*64 if bad and i==8191 else "f"*64)
                f.write(json.dumps(dict(index=i,phase=phase,domain=dom,input_sha256=sha,output_sha256=outputs[-1],
                                        input_tokens=1024,output_tokens=1,start_s=start,end_s=start+2,ttft_ms=1000))+"\n")
        summary=dict(header,completed=8192,requests=8192,probes=0,errors=0,unsubmitted=0,valid=True,
                     duration_s=130,requests_per_s=8192/130,output_tokens_per_s=8192/130,
                     outputs_sha256=w.digest(outputs),workload_sha256=w.FROZEN,unique_inputs=8192,
                     mean_ttft_ms=1000,p95_ttft_ms=1000)
        (d/"summary.json").write_text(json.dumps(summary))
        return d

    def test_prefix_and_concurrent_tail(self):
        # A long first job overlaps every other completion.
        records=[(0,9,60),(1,3,40),(2,5,30),(3,7,20)]
        x=w.measure(records,1,duration=9.1)
        self.assertEqual(x["start_s"],1)
        self.assertEqual(x["finish_s"],7)
        self.assertEqual(x["dropped_still_inflight_at_first_send"],1)
        self.assertEqual(x["completion_start_s"],3)
        self.assertEqual(x["completion_finish_s"],9)
        self.assertEqual(x["inflight_at_completion_cut"],3)
        self.assertEqual(x["p50_ttft_ms"],30)
        self.assertEqual(x["p99_ttft_ms"],40)
        self.assertAlmostEqual(w.measure(records,0,duration=9.1)["requests_per_s"],4/9.1)
        y=w.measure([(0,1,100),(0,1,200),(1,2,100)],1)
        self.assertEqual(y["ties_after_k"],1)
        self.assertEqual(y["strictly_later_rate_req_s"],1)
        self.assertEqual(y["completion_rate_req_s"],2)

    def test_historical_and_variants(self):
        self.trial()
        self.trial("aero")
        self.trial("aero",audit=True)
        out=self.root/"out"
        with contextlib.redirect_stdout(io.StringIO()):
            t=w.analyze([self.root],out)
        self.assertEqual((len(t["main"]),len(t["domains"]),len(t["diagnostics"])),(10,20,15))
        self.assertEqual({r["matching_requests"] for r in t["main"]},{8192})
        self.assertEqual({r["scope"] for r in t["domains"]},{"book","prover"})
        self.assertEqual(t["main"][0]["span_s"],130)
        self.assertAlmostEqual(t["main"][1]["span_s"],125)
        self.assertEqual(t["main"][-1]["requests"],8192-1024)
        self.assertEqual(t["main"][-1]["last_index"],8191)
        self.assertAlmostEqual(t["main"][-1]["drain_gap_ms"],1000)
        self.assertTrue(all("audit" in r["status"] for r in t["diagnostics"]))
        self.assertNotIn("input_sha256",(out/"main.csv").read_text())
        self.assertNotIn(str(self.root),(out/"main.csv").read_text())
        with self.assertRaisesRegex(ValueError,"fresh"): w.analyze([self.root],out)

    def test_mismatch_and_corruption(self):
        self.trial()
        path=self.trial("aero",bad=True)
        with contextlib.redirect_stdout(io.StringIO()):
            t=w.analyze([self.root],self.root/"new")
        self.assertEqual(len(t["main"]),5)
        self.assertEqual(t["diagnostics"][0]["matching_requests"],8191)
        file=path/"requests.jsonl"
        file.write_text(file.read_text().replace('"index": 1,','"index": 0,',1))
        with self.assertRaisesRegex(ValueError,"Bad request"): w.load(path)


if __name__=="__main__":
    unittest.main()
