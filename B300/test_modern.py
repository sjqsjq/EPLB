"""Ensure separate runtimes and evidence levels for all four models."""
import csv
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import modern, run, engine, capture_modern, patch_route_recorder
else:
    import modern, run, engine, capture_modern, patch_route_recorder


class FourModelTests(unittest.TestCase):
    def test_modern_launch_is_native_only(self):
        for mid in modern.NEW:
            for ep8 in (False, True):
                cmd = modern.launch("/models/"+mid, mid, 31081, ep8)
                self.assertNotIn("--enable-aero", cmd)
                self.assertNotIn("--quantization", cmd)
                self.assertNotIn("--disable-cuda-graph", cmd)
                self.assertIn("--disable-prefill-cuda-graph", cmd)
                self.assertIn("--disable-decode-cuda-graph", cmd)
                self.assertEqual("--ep-size" in cmd, ep8)
                self.assertEqual("--language-model-only" in cmd, ep8 and mid == "v41flash")
            with self.assertRaises(ValueError):
                engine.build("/missing", "aero", 8, 31080, mid)
        with self.assertRaises(ValueError):
            modern.launch("/models/v3", "v3", 31080, False)

    def test_private_graph_disabled_only_for_flash(self):
        variable = "SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS"
        self.assertEqual(modern.runtime_env("v41flash")[variable], "0")
        self.assertNotIn(variable, modern.runtime_env("glm53"))

    def test_capture_separates_dp_slices_and_shared_experts(self):
        for mid in modern.NEW:
            cmd = capture_modern.launch("/models/"+mid, mid, 31082)
            for opt in ("--attn-dp-size", "--ep-size", "--tp-size"):
                self.assertEqual(cmd[cmd.index(opt)+1], "8")
            self.assertIn("--disable-shared-experts-fusion", cmd)
            self.assertIn("per_pass", cmd)
            self.assertNotIn("--enable-eplb", cmd)
            self.assertNotIn("--enable-aero", cmd)

    def test_recorder_controls_are_authenticated(self):
        for command in ("start", "stop", "dump"):
            req = capture_modern.recorder_request("http://127.0.0.1:31082", command, "test-only")
            self.assertEqual(req.get_header("Authorization"), "Bearer test-only")
            self.assertEqual(req.get_method(), "POST")
            self.assertEqual(req.selector, "/" + command + "_expert_distribution_record")
            with self.assertRaises(ValueError):
                capture_modern.recorder_request("http://127.0.0.1:31082", command, "")

    def test_recorder_patch_tracks_api_and_is_idempotent(self):
        for modern_api in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                package = Path(tmp)
                info = package/"srt/model_executor/forward_batch_info.py"
                info.parent.mkdir(parents=True)
                info.write_text(("global_" if modern_api else "") + "num_token_non_padded_cpu: int")
                recorder = package/"srt/eplb/expert_distribution.py"
                recorder.parent.mkdir()
                recorder.write_text("""class Recorder:
    def start(self, forward_batch):
        for gatherer_key, gatherer in self._single_pass_gatherers.items():
            gatherer.reset()
            gatherer.on_forward_pass_start(forward_batch)
    def end(self):
        for gatherer_key, gatherer in self._single_pass_gatherers.items():
            single_pass_data = gatherer.collect()
""")
                patch_route_recorder.patch(package)
                first = recorder.read_text()
                self.assertEqual("parallel.attn_dp_size" in first, modern_api)
                self.assertEqual("forward_batch.global_num_token_non_padded_cpu" in first, modern_api)
                self.assertIn("single_pass_data.update(self._capture_forward)", first)
                patch_route_recorder.patch(package)
                self.assertEqual(first, recorder.read_text())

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
