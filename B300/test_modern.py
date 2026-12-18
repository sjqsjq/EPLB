"""Ensure separate runtimes and evidence levels for all four models."""
import csv
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import modern, run, engine
else:
    import modern, run, engine


class FourModelTests(unittest.TestCase):
    def test_modern_launch_is_native_only(self):
        for mid in modern.NEW:
            for ep8 in (False, True):
                cmd = modern.launch("/models/"+mid, mid, 31081, ep8)
                self.assertNotIn("--enable-aero", cmd)
                self.assertNotIn("--quantization", cmd)
                self.assertEqual("--ep-size" in cmd, ep8)
            with self.assertRaises(ValueError):
                engine.build("/missing", "aero", 8, 31080, mid)
        with self.assertRaises(ValueError):
            modern.launch("/models/v3", "v3", 31080, False)

    def test_first_pass(self):
        for mid, count in (("q235", 17), ("v3", 10)):
            jobs = list(run.trials(["pilot", "main"], mid, 1))
            self.assertEqual(len(jobs), count)
            self.assertTrue(all(j.model_id == mid for j in jobs))
            self.assertEqual(any(j.method == "static" for j in jobs), mid == "q235")
        for arm in ("identity", "eplb", "aero"):
            cmd, _ = engine.build("/missing", arm, 8, 31080, "v3")
            self.assertIn("--disable-shared-experts-fusion", cmd)
        for ep, arm in [(4, "identity"), (8, "static")]:
            with self.assertRaises(ValueError):
                engine.build("/missing", arm, ep, 31080, "v3")
        self.assertEqual({j.method for j in run.trials(["main"], "v3", 1, "identity")},
                         {"aero", "identity"})

    def test_native_export_requires_completion_and_excludes_private_fields(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"probe").mkdir()
            run.write(root/"probe"/"summary.json", dict.fromkeys(modern.METRICS, 1) |
                      {"valid": True, "private": "secret"})
            out = root/"out"
            modern.export(root, out, {})
            self.assertFalse(out.exists())
            run.write(root/"probe"/"done.json", {})
            modern.export(root, out, {"model_id":"glm53"})
            with (out/"summary.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["method"], "native_only")
            self.assertNotIn("private", row)
