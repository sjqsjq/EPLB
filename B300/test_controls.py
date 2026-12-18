"""CPU regression tests for opt-in SGLang controls, including the real planner."""
from functools import partial
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

# Reuse the existing CPU emulation of the SGLang worker and CUDA IPC transport.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OEPLB" / "tests"))
import test_padding_integration as workers
from src.config import PBOEPLBConfig
from src.paper_scheduler import PaperScheduler


def make_worker(variant):
    with patch.object(workers, "PBOEPLBConfig",
                      partial(PBOEPLBConfig, experiment_variant=variant)):
        return workers.make_controller(0, 2, "fixed", window=16, aero=True)


class ControlTests(unittest.TestCase):
    def test_config_opt_in(self):
        with patch.dict(os.environ, AERO_EXPERIMENT_VARIANT="fixed32"):
            cfg = PBOEPLBConfig.from_server_args(SimpleNamespace(enable_aero=True))
        self.assertEqual(cfg.regular_window, 32)
        self.assertEqual(vars(cfg)["experiment_variant"], "fixed32")
        self.assertTrue(cfg.async_migration)
        self.assertEqual(cfg.padding_mode, "padded")
        for settings in ({"experiment_variant": "fixed16"},
                         {"experiment_variant": "typo", "enable_aero": True},
                         {"enable_aero": True, "always_record": True},
                         {"enable_aero": True, "experiment_variant": "all16",
                          "padding_mode": "raw"}):
            with self.assertRaises(ValueError):
                PBOEPLBConfig(**settings)
        self.assertIsInstance(make_worker("")._aero, PaperScheduler)

    def test_fixed_window_and_gate(self):
        counts = workers.torch.ones(1, 6).numpy()
        for variant, size in (("fixed16", 16), ("fixed32", 32), ("fixed64", 64),
                              ("all16", 16), ("immediate16", 16)):
            with self.assertLogs("src.controller", "INFO") as log:
                ctrl = make_worker(variant)
            self.assertIn("[B300] variant=" + variant, "\n".join(log.output))
            self.assertEqual(ctrl._aero.window_size, size)
            self.assertEqual(ctrl._aero.sample_interval, 1)
            for _ in range(4):
                self.assertTrue(ctrl._aero.evaluate(counts, 0.0, 1).should_plan)
            self.assertFalse(ctrl._aero.evaluate(counts, 1.0, 0).should_plan)
            self.assertFalse(ctrl._aero.evaluate(counts, 1.0, 5, True).should_plan)
            for _ in range(size - 1):
                workers.run_forward(ctrl, "idle", [])
            self.assertEqual(ctrl.window_count, 0)
            workers.run_forward(ctrl, "idle", [])
            self.assertEqual(ctrl.window_count, 1)
            self.assertEqual(ctrl.total_swaps, 0)

    def test_all_phase_keeps_valid_filter(self):
        for variant in ("all16", "fixed16"):
            ctrl = make_worker(variant)
            ctrl._padding_work._min_tokens = 3
            workers.run_forward(ctrl, "prefill", [0, 0, 0])
            workers.run_forward(ctrl, "decode", [4, 4])  # below filter
            workers.run_forward(ctrl, "decode", [1, 1, 1, 1], valid=3)
            workers.run_forward(ctrl, "mixed", [2, 2, 2, 5], prefill_prefix=3)
            counts, _ = ctrl._load_snapshot()
            expected = [3, 3, 3, 0, 0, 1] if variant == "all16" else [3, 0, 3, 0, 0, 0]
            self.assertEqual(counts.tolist(), [expected])

    def test_only_immediate_control_commits_before_next_forward(self):
        for variant in ("fixed16", "immediate16"):
            ctrl = make_worker(variant)
            with self.assertLogs("src.controller", "INFO") as log:
                for _ in range(16):
                    workers.run_forward(ctrl, "prefill", [0]*5 + [1]*5 + [2, 3])
            window = next(msg for msg in log.output if "[AERO] window=" in msg)
            self.assertIn("state=FIXED", window)
            self.assertIn("swaps=1 worst_ratio=1.66667", window)
            ctrl.async_executor.ipc.stage.assert_called_once()
            self.assertEqual(ctrl.total_swaps, int(variant == "immediate16"))
            self.assertEqual(ctrl.async_executor.busy, variant == "fixed16")
            workers.run_forward(ctrl, "idle", [])
            ctrl.async_executor.ipc.install.assert_called_once()
            self.assertEqual(ctrl.total_swaps, 1)
            self.assertEqual(ctrl._meta.physical_to_logical_map.tolist(), [[4, 1, 2, 3, 0, 5]])


if __name__ == "__main__":
    unittest.main()
