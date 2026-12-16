"""Exercise real window, planner and commit ordering with fake GPU transport."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from OEPLB.src.async_swapper import _IpcMigration
from OEPLB.src.paper_scheduler import PaperScheduler
from OEPLB.vllm_a800.runtime import Runtime


class TestWorkerCycle(unittest.TestCase):
    def fake_runtime(self):
        r = Runtime.__new__(Runtime)
        r.layers, r.world, r.rank, r.group = 2, 8, 0, None
        r.counts = torch.zeros((2, 128), dtype=torch.int32)
        r.state = SimpleNamespace(should_record_tensor=torch.tensor(False))
        r.native_record = False
        r.min_tokens, r.budget, r.minimum = 32, 10, 1
        r.mapping = np.tile(np.arange(128), (2, 1))
        r.schedule = PaperScheduler(8, regular_window=2, recovery_window=1)
        r.owned = slice(None)  # inject all eight owners' already-reduced histograms
        r.step = r.elapsed = r.commits = 0
        r.pending = None
        r.window = torch.zeros((2, 2, 128), dtype=torch.int32)
        r.history, r.sizes, r.alignments = [], [], []
        r.ipc = MagicMock()
        r.ipc.gather.side_effect = lambda x: [x] * 8
        r.ipc.stage.side_effect = lambda ops, weights: ops
        r.ipc.install.side_effect = lambda ops: ops
        r.model = SimpleNamespace(expert_weights=[])
        r.ms = SimpleNamespace()
        return r

    @staticmethod
    def sample(r):
        # 352 prompt tokens * top-8 = 2816 counts in each layer.
        r.begin([352], [0], [352])
        assert r.record and r.state.should_record_tensor.item()
        r.counts.fill_(16)
        r.counts[:, :16] = 64
        r.blocks = [16, 16]
        r.finish()

    @patch("OEPLB.vllm_a800.runtime.dist.all_reduce")
    @patch("OEPLB.vllm_a800.runtime.emit")
    def test_stage_then_commit_after_intervening_forward(self, emit, reduce):
        r = self.fake_runtime()
        initial = r.mapping.copy()
        self.sample(r)
        self.sample(r)
        reduce.assert_called_once()
        self.assertEqual(emit.call_args.kwargs["action"], "staged")
        self.assertIsNotNone(r.pending)
        np.testing.assert_array_equal(r.mapping, initial)
        r.ipc.install.assert_not_called()

        def commit(ms, target):
            r.ipc.install.assert_called_once()
            ms.logical_to_physical_map = torch.argsort(target, dim=1).unsqueeze(-1)
        module = SimpleNamespace(_commit_eplb_maps=commit)
        with patch.dict(sys.modules, {"vllm.distributed.eplb.eplb_state": module}):
            self.sample(r)
        self.assertEqual(emit.call_args.kwargs["event"], "commit")
        self.assertEqual(emit.call_args.kwargs["step"], 3)
        self.assertFalse(np.array_equal(r.mapping, initial))
        np.testing.assert_array_equal(r.history[0], initial)
        self.assertIsNone(r.pending)
        # Decode contributes no rows but closes the next evaluation window.
        r.begin([1], [352], [352])
        self.assertFalse(r.state.should_record_tensor.item())
        r.finish()
        self.assertEqual(emit.call_args.kwargs["sampled"], 1)
        self.assertAlmostEqual(emit.call_args.kwargs["d"], 0, places=10)

    @patch("OEPLB.vllm_a800.runtime.emit")
    def test_disagreement_precedes_transfer(self, _emit):
        r = self.fake_runtime()
        r.ipc.gather.side_effect = lambda value: [value, b"other"]
        self.sample(r)
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.sample(r)
        r.ipc.stage.assert_not_called()

    @patch("OEPLB.vllm_a800.runtime.emit")
    def test_discard_before_shutdown(self, emit):
        r = self.fake_runtime()
        pending = SimpleNamespace(stage_error=None, done=MagicMock(), pointer=1, peers={},
                                  receives=[(MagicMock(), 0)])
        r.pending = (pending, r.mapping, 16)
        transport = _IpcMigration.__new__(_IpcMigration)
        transport.device = 0
        transport.gather = lambda x: [x] * 8
        transport.release = MagicMock()
        r.ipc = transport
        with patch("torch.cuda.synchronize"):
            r.shutdown()
        pending.done.synchronize.assert_called_once()
        pending.receives[0][0].copy_.assert_not_called()
        transport.release.assert_called_once_with({}, 1)
        self.assertIsNone(r.pending)
        self.assertEqual(emit.call_args.kwargs["event"], "shutdown_drain")


if __name__ == "__main__":
    unittest.main()
