import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import preflight as p
else:
    import preflight as p


class PreflightTests(unittest.TestCase):
    def test_separate_runtime_only(self):
        for alias in ("glm53", "v41flash"):
            with self.assertRaisesRegex(ValueError, "separate runtime"):
                p.strict_checks({"model": {"model_id": alias}})

    def test_gpus(self):
        p.check_devices([(10, 3)] * 8)
        for bad in ([(10, 3)] * 4, [(10, 3)] * 7 + [(10, 0)]):
            with self.assertRaises(RuntimeError):
                p.check_devices(bad)

    def test_overlay_audit(self):
        with tempfile.TemporaryDirectory() as root:
            pkg = Path(root) / "sglang"
            src = Path(root) / "origin"
            src.mkdir()
            for path, markers in p.HOOKS.items():
                hook = pkg / "srt" / path
                hook.parent.mkdir(parents=True, exist_ok=True)
                hook.write_text("\n".join(markers))
            mgr = pkg / "srt/managers/pb_oeplb"
            mgr.mkdir(parents=True)
            (src / "controller.py").write_text("ok")
            (mgr / "controller.py").write_text("ok")
            self.assertTrue(p.source_audit(pkg, src))
            (mgr / "controller.py").write_text("old")
            with self.assertRaisesRegex(ValueError, "outdated"):
                p.source_audit(pkg, src)

    def test_model(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)
            cfg = dict(model_type="qwen3_moe", num_hidden_layers=94, num_experts=128,
                       num_experts_per_tok=8, hidden_size=4096, moe_intermediate_size=1536,
                       quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
            (model / "config.json").write_text(json.dumps(cfg))
            (model / "model.safetensors.index.json").write_text('{"weight_map":{"x":"file.safetensors"}}')
            for name in ("tokenizer.json", "tokenizer_config.json", "file.safetensors"):
                (model / name).write_text("demo")
            self.assertEqual(p.check_model(model)["shards"], 1)
            (model / "file.safetensors").write_text("")
            with self.assertRaises(ValueError):
                p.check_model(model)

    def test_inventory_private_and_strict_fails_closed(self):
        with tempfile.TemporaryDirectory() as d, patch.object(p, "inventory", side_effect=lambda _: {}):
            out = Path(d) / "private/host.json"
            self.assertEqual(p.main(["--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())["status"], "inventory_only")
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            with patch.object(p, "strict_checks", side_effect=RuntimeError("no CUDA")):
                self.assertEqual(p.main(["--strict", "--out", str(out)]), 1)
                self.assertEqual(json.loads(out.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
