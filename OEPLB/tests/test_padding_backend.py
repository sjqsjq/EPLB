"""CPU checks for backend selection independently of installed GPU libraries."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PBOEPLBConfig, resolve_padding_alignment


class PaddingBackendTest(unittest.TestCase):
    def setUp(self):
        cuda_build = patch("torch.version.hip", None)
        cuda_build.start()
        self.addCleanup(cuda_build.stop)
        self.args = SimpleNamespace(
            ep_size=8, tp_size=8, dp_size=8, enable_dp_attention=True,
            moe_runner_backend="deep_gemm", moe_a2a_backend="deepep", deepep_mode="auto",
        )
        self.runner = SimpleNamespace(
            server_args=self.args, device="cuda",
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe")),
        )
        self.cfg = PBOEPLBConfig()

    def resolve(self):
        return resolve_padding_alignment(self.cfg, self.runner)

    def test_deepep_uses_dispatcher_value_for_normal_execution(self):
        module = SimpleNamespace(normal_expert_alignment=lambda: 96)
        with patch.dict(sys.modules, {"sglang.srt.layers.moe.token_dispatcher.deepep": module}):
            self.assertEqual(self.resolve(), ("fixed", 96, False))
            self.cfg.always_record = True
            self.assertEqual(self.resolve()[0], "raw")
            self.args.deepep_mode = "normal"
            self.assertEqual(self.resolve(), ("fixed", 96, False))
            with patch.dict(os.environ, {"SGLANG_SCHEDULER_SKIP_ALL_GATHER": "true"}):
                self.assertEqual(self.resolve()[0], "raw")
            module.normal_expert_alignment = lambda: 1
            self.assertEqual(self.resolve()[0], "raw")

    def test_masked_and_unknown_backends_have_no_inferred_tile(self):
        self.args.deepep_mode = "low_latency"
        self.assertEqual(self.resolve()[0], "raw")
        self.cfg.padding_mode = "padded"
        with self.assertRaisesRegex(ValueError, "masked low-latency"):
            self.resolve()
        self.args.moe_runner_backend = "cutlass"
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            self.resolve()
        self.cfg.padding_mode = "raw"
        self.assertEqual(self.resolve()[0], "raw")

    def test_triton_requires_runner_hook_and_replicated_routes(self):
        self.args.moe_a2a_backend, self.args.moe_runner_backend = "none", "triton"
        self.args.dp_size = 1
        hooked = SimpleNamespace(record_oeplb_triton_block=lambda *args: None)
        with patch("src.config.import_module", side_effect=[ImportError(), hooked]):
            self.assertEqual(self.resolve(), ("dynamic", None, True))
        with patch("src.config.import_module", side_effect=ImportError()):
            self.assertEqual(self.resolve()[0], "raw")
        self.args.dp_size = 8
        self.cfg.padding_mode = "padded"
        with self.assertRaisesRegex(ValueError, "dp=8"):
            self.resolve()

    def test_automatic_runner_uses_native_fp8_selection_and_triton_hook(self):
        self.args.moe_runner_backend = "auto"
        self.runner.model_config.quantization = "fp8"
        module = SimpleNamespace(normal_expert_alignment=lambda: 128)
        with patch.dict(sys.modules, {"sglang.srt.layers.moe.token_dispatcher.deepep": module}):
            self.assertEqual(self.resolve(), ("fixed", 128, False))
            module.normal_expert_alignment = lambda: 1
            self.assertEqual(self.resolve()[0], "raw")
        self.args.moe_a2a_backend, self.args.dp_size = "none", 1
        triton = SimpleNamespace(record_oeplb_triton_block=lambda *args: None)
        with patch("src.config.import_module", return_value=triton):
            for quantization in (None, "fp8"):
                self.runner.model_config.quantization = quantization
                self.assertEqual(self.resolve(), ("dynamic", None, True))
            self.args.kt_weight_path = "cpu-experts"
            self.assertEqual(self.resolve()[0], "raw")

    def test_explicit_cli_overrides_environment(self):
        self.args.enable_pb_oeplb = True
        with patch.dict(os.environ, {"OEPLB_PADDING_MODE": "padded"}):
            self.assertEqual(PBOEPLBConfig.from_server_args(self.args).padding_mode, "padded")
            self.args.pb_oeplb_padding_mode = "raw"
            self.assertEqual(PBOEPLBConfig.from_server_args(self.args).padding_mode, "raw")


if __name__ == "__main__":
    unittest.main()
