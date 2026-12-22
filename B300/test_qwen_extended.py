"""CPU-only tests of the one-day extension. No inference services or network."""
import fcntl
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import qwen_extended as ex
else:
    import qwen_extended as ex


class ExtensionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.private = self.root/"private"
        self.base = dict(end=ex.OLD_END, config={"model": "q235"})
        self.old = self.private/"q235-prover-book-01"
        for folder in [self.old, self.private/"q235-prefill-01"]:
            folder.mkdir(parents=True)
            ex.run.write(folder/"manifest.json", self.base)
        self.args = SimpleNamespace(root=self.root, until="2026-12-23T03:08:21Z", confirmed=True,
                                    concurrency=ex.LEVELS, prepare_only=False, through="eplb")
        self.new = dict(self.base, end=ex.MAX_END, code_sha="abc")
        self.calls = []
        for p in [patch.dict(os.environ), patch.object(ex.time, "time", return_value=ex.OLD_END),
                  patch.object(ex.run, "event"), patch.object(ex.run, "check_pilot"),
                  patch.object(ex.run, "session", return_value=self.new),
                  patch.object(ex.run, "run_one", side_effect=self.finish),
                  patch.object(ex.export, "read_run", side_effect=lambda path:(ex.run.read(path),[],[])),
                  patch.object(ex.export, "compare", return_value={"matching_requests":8192}),
                  patch.object(ex.pb, "verify_service"), patch.object(ex.pb, "timings"),
                  patch.object(ex.pb, "report")]:
            p.start()
            self.addCleanup(p.stop)

    def finish(self, args, folder, job, manifest):
        self.calls.append((job.concurrency,job.method))
        self.assertEqual(folder.name, f"q235-prover-book-{job.concurrency}")
        self.assertEqual((job.ep,job.count,job.scenario,job.input_len,job.output_len),
                         (8,8192,"prover_book",1024,1))
        d = folder/"runs"/job.key
        d.mkdir(parents=True)
        ex.run.write(d/"done.json", dict(method=job.method,workload_sha256=ex.original.REGROUPED,
                                        code_sha="abc",drain_gap_ms=0.5,requests_per_s=1))

    def test_deadline_and_confirmation(self):
        check = lambda: ex.check_extension(self.args, self.base, self.base)
        self.assertEqual(check(), ex.MAX_END)
        self.args.until = "2026-12-22T23:00:00Z"
        self.assertLess(check(), ex.MAX_END)
        self.args.confirmed = False
        with self.assertRaises(ValueError): check()
        self.args.confirmed = True
        with self.assertRaises(ValueError):
            ex.check_extension(self.args, self.base, {"end": ex.OLD_END+1})
        for s in ["2026-12-22T03:08:21Z","2026-12-23T03:08:22Z","2026-12-23T02:00:00"]:
            self.args.until = s
            with self.assertRaises(ValueError): check()

    def test_unchanged_input(self):
        src = self.old/"inputs"/ex.original.trial("identity").stream
        src.parent.mkdir()
        src.write_bytes(b"fixture")
        src.with_suffix(".sha256").write_text(ex.run.sha(src))
        ex.run.write(src.with_suffix(".metadata.json"), {})
        folder = self.private/"frozen"
        folder.mkdir()
        spec = dict(scenario="prover_book", count=8192,input_len=1024,output_len=1,
                    workload_sha256=ex.original.REGROUPED)
        with patch.object(ex.original.client, "prepare", return_value=([],spec)):
            ex.copy_stream(self.old,folder)
            ex.copy_stream(self.old,folder)
            dst = folder/"inputs"/src.name
            self.assertEqual(dst.read_bytes(),src.read_bytes())
            dst.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                ex.copy_stream(self.old,folder)
            self.assertEqual(src.read_bytes(),b"fixture")
            self.assertEqual(dst.read_bytes(),b"corrupt")

    @patch.object(ex, "copy_stream")
    def test_queued_resume(self, _copy):
        self.args.through = "identity"
        self.args.concurrency = [256]
        ex.launch(self.args)
        self.args.through = "eplb"
        self.args.concurrency = ex.LEVELS
        ex.launch(self.args)
        ex.launch(self.args)
        self.assertEqual(self.calls,[(c,m) for c in ex.LEVELS for m in ex.pb.METHODS])
        self.assertEqual(ex.run.read(self.old/"manifest.json"), self.base)
        self.assertEqual(ex.run.read(self.private/"q235-prefill-01/manifest.json"), self.base)
        self.assertEqual(ex.pb.verify_service.call_args.kwargs, {"concurrency":64})
        self.assertEqual(ex.pb.report.call_args.kwargs, {"concurrency":64})

    @patch.object(ex, "copy_stream")
    def test_failure_stops_group_and_preserves_diagnostics(self, _copy):
        def match(a,b):
            return dict(matching_requests=0 if a[0]["method"]=="aero" and len(self.calls)==2 else 8192)
        ex.export.compare.side_effect = match
        with self.assertRaisesRegex(RuntimeError, "256"):
            ex.launch(self.args)
        self.assertEqual(self.calls[:3],[(256,"identity"),(256,"aero"),(512,"identity")])
        self.assertEqual(len(self.calls),10)
        self.assertEqual(self.calls[-1],(64,"eplb"))

    @patch.object(ex, "copy_stream")
    def test_lock_and_reserve(self, _copy):
        with (self.private/".campaign.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError): ex.launch(self.args)
        with patch.object(ex.time,"time",return_value=ex.MAX_END-8099):
            with self.assertRaises(InterruptedError): ex.launch(self.args)
        self.assertEqual(self.calls,[])

    def test_no_repeats_or_old_alias(self):
        for choices in [[128],[256,256]]:
            self.args.concurrency = choices
            with self.assertRaises(ValueError): ex.launch(self.args)
        (self.private/"q235-prover-book-256").symlink_to(self.old, target_is_directory=True)
        self.args.concurrency=[256]
        with self.assertRaises(ValueError): ex.launch(self.args)
        self.assertEqual(self.calls,[])


if __name__ == "__main__":
    unittest.main()
