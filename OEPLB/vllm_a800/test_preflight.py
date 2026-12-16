"""Hardware-independent tests for the A800 preflight."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    from . import preflight as pf
except ImportError:
    import preflight as pf


def query(kind, fields):
    if kind == "compute-apps":
        return []
    if "mig" in fields:
        return [[f"GPU-{i}", "Disabled", "0", "Default"] for i in range(8)]
    return [[str(i), f"GPU-{i}", "NVIDIA A800-SXM4-80GB", "81920", "0", "580.126"] for i in range(8)]


class Check(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.report = {"errors": [], "warnings": []}

    def test_shards(self):
        (self.root / "tokenizer.json").write_text("{}")
        (self.root / "config.json").write_text(json.dumps(pf.MODEL_SHAPE))
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
        (self.root / "a.safetensors").write_bytes(b"0")
        with self.assertRaises(FileNotFoundError):
            pf.check_model(self.root)
        (self.root / "b.safetensors").write_bytes(b"1")
        with self.assertRaisesRegex(ValueError, "undersized"):
            pf.check_model(self.root)
        with patch.object(pf, "MIN_WEIGHT_BYTES", 2):
            self.assertEqual(pf.check_model(self.root)["weights"], 2)
        for cfg in ({"num_experts": 64}, {"quantization_config": {"quant_method": "fp8"}}):
            (self.root / "config.json").write_text(json.dumps({**pf.MODEL_SHAPE, **cfg}))
            with self.assertRaisesRegex(ValueError, "num_experts|quantized"):
                pf.check_model(self.root)

    def test_triton_binding(self):
        mod = self.root / "triton_moe.py"
        text = "class TritonExperts:\n    def apply(self, topk_ids, expert_map): pass"
        req = pf.REQUIRED[pf.MOE + "experts/triton_moe.py"]
        mod.write_text(text)
        with self.assertRaisesRegex(ValueError, "direct import"):
            pf.inspect_api(mod, req)
        binding = "from .fused_moe import _prepare_expert_assignment\n"
        mod.write_text(binding + text)
        self.assertIn("TritonExperts.apply", pf.inspect_api(mod, req)["symbols"])
        mod.write_text(binding + text.replace("expert_map", "bad"))
        with self.assertRaisesRegex(ValueError, "expert_map"):
            pf.inspect_api(mod, req)

    def test_software(self):
        spec = SimpleNamespace(submodule_search_locations=[str(self.root)])
        with patch.object(pf.importlib.util, "find_spec", return_value=spec), \
                patch.object(pf.md, "version", return_value="0.33.0+cu130"), \
                patch.object(pf.sys, "version_info", (3, 12)), patch.object(pf, "REQUIRED", {}):
            pf.check_software(self.report)
            self.assertFalse(self.report["errors"])
            self.assertIn("__init__.py", self.report["warnings"][0])
            with patch.object(pf.md, "version", return_value="0.33.1"):
                pf.check_software(self.report)
                self.assertTrue(self.report["errors"])

    @patch.dict(pf.os.environ, {"CUDA_VISIBLE_DEVICES": "7,6,5,4,3,2,1,0"})
    def test_health(self):
        with patch.object(pf, "query", side_effect=query):
            pf.check_idle(self.report)
        self.assertEqual(self.report["gpus"][0]["index"], 7)
        for failure in ["pid", "ecc", "mig", "ram", "model"]:
            def bad(kind, fields):
                records = query(kind, fields)
                if kind == "compute-apps" and failure == "pid":
                    return [["GPU-0", "9999"]]
                if "mig" in fields:
                    if failure == "ecc":
                        records[-1][2] = "1"
                    if failure == "mig":
                        records[3][1] = "Enabled"
                elif kind == "gpu":
                    if failure == "ram":
                        records[4][4] = "4096"
                    if failure == "model":
                        records[2][2] = "A100"
                return records
            with self.subTest(failure), patch.object(pf, "query", side_effect=bad), self.assertRaises(ValueError):
                pf.check_idle(self.report)
        with patch.dict(pf.os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}), \
                patch.object(pf, "query", side_effect=query), self.assertRaisesRegex(ValueError, "8 visible"):
            pf.check_idle(self.report)

    def test_report_on_failure_and_no_overwrite(self):
        out = self.root / "env.json"
        with patch.object(pf, "check_software"), patch.object(pf, "check_idle", side_effect=ValueError("busy")), \
                patch.object(pf, "check_cuda") as cuda, patch.object(pf, "command", return_value="ok"), \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pf.main(["--out", str(out)]), 1)
            old = out.read_text()
            self.assertFalse(json.loads(old)["ok"])
            self.assertIn("busy", old)
            cuda.assert_not_called()
            with self.assertRaises(SystemExit):
                pf.main(["--out", str(out)])
            self.assertEqual(old, out.read_text())

    def test_cuda_peer_coverage(self):
        dev = SimpleNamespace(name="NVIDIA A800", major=8, total_memory=80 * 1024**3)
        cuda = SimpleNamespace(device_count=lambda: 8, get_device_properties=lambda i: dev,
                               can_device_access_peer=lambda i, j: (i, j) != (2, 3))
        dist = SimpleNamespace(is_nccl_available=lambda: True, is_gloo_available=lambda: True)
        torch = SimpleNamespace(cuda=cuda, distributed=dist, version=SimpleNamespace(cuda="13.0"))
        self.report.update(versions={}, gpus=[{"uuid": f"GPU-{i}"} for i in range(8)])
        with patch.dict(pf.sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "peer access"):
                pf.check_cuda(self.report)
            self.assertEqual(self.report["missing_peer_links"], [[2, 3]])
            cuda.can_device_access_peer = lambda i, j: True
            pf.check_cuda(self.report)
            self.assertEqual(self.report["missing_peer_links"], [])


if __name__ == "__main__":
    unittest.main()
