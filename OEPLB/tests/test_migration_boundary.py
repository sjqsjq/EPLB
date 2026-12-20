"""CPU regressions for placement publication on the model worker."""

from datetime import timedelta
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.async_swapper import AsyncSwapExecutor, _IpcMigration, _tensor_digest, final_slot_sources
from src.controller import PBOEPLBController
from src.padding_work import PaddingWorkAccumulator
from src.rebalancer import SwapOp


def run_gloo_swap(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        # Slot 2 moves twice. Each rank holds two experts with distinct scales.
        weights = torch.arange(2 * rank, 2 * rank + 2).float().unsqueeze(-1)
        scales = weights.clone() + 10
        runner = SimpleNamespace(model=SimpleNamespace(
            routed_experts_weights_of_layer={0: [weights, scales]}))
        executor = AsyncSwapExecutor(runner, my_rank=rank, num_local=2)
        plan = [SwapOp(0, 0, 2, 0, 1, 0, 2, 0), SwapOp(0, 2, 1, 1, 0, 0, 1, 0)]
        executor.begin(plan)
        executor.try_finish(force_wait=True)
        expected = torch.tensor([[2, 0], [1, 3]])[rank].float().unsqueeze(-1)
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(scales, expected + 10)
    finally:
        dist.destroy_process_group()


class MigrationBoundaryTest(unittest.TestCase):
    def setUp(self):
        # A non-identity initial placement and a repeated physical slot.
        self.plan = [SwapOp(1, 0, 2, 0, 0, 2, 3, 0),
                     SwapOp(1, 2, 1, 0, 0, 2, 0, 0)]
        self.mapping = torch.tensor([[0, 1, 2, 3], [2, 0, 3, 1]])
        inv = self.mapping.argsort(dim=1)
        all_slots = torch.full((2, 4, 4), -1, dtype=torch.long)
        all_slots[:, :, 0] = inv
        self.meta = SimpleNamespace(
            physical_to_logical_map=self.mapping.clone(),
            physical_to_logical_map_cpu=self.mapping.clone(),
            logical_to_all_physical_map=all_slots.clone(),
            logical_to_all_physical_map_cpu=all_slots.clone(),
            logical_to_rank_dispatch_physical_map=inv.clone(),
            logical_to_all_physical_map_num_valid=torch.ones_like(inv),
        )
        self.weights = self.mapping[1].float().unsqueeze(-1).clone()
        self.scales = self.weights.clone() + 10
        runner = SimpleNamespace(model=SimpleNamespace(
            routed_experts_weights_of_layer={1: [self.weights, self.scales]}))
        self.executor = AsyncSwapExecutor(runner, my_rank=0, num_local=4)
        ctrl = self.ctrl = object.__new__(PBOEPLBController)
        ctrl.async_executor = self.executor
        ctrl._padding_work = ctrl._padded_load = None
        ctrl._unflushed_samples = False
        ctrl.load = torch.tensor([[1, 2, 3, 4], [12, 10, 13, 11]])
        ctrl._fetch_metadata = lambda: self.meta
        ctrl._pending_begin_s = ctrl._cum_swap_s = 0.0
        ctrl._prof_finalize_ns = ctrl.total_swaps = 0
        ctrl.window_count = 1

    def test_composition_handles_cycles_and_cancelled_moves(self):
        self.assertEqual(final_slot_sources(self.plan), {(1, 0): 2, (1, 2): 1, (1, 1): 0})
        self.assertEqual(final_slot_sources(self.plan + self.plan[::-1]), {})

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_synchronous_two_rank_exchange(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(run_gloo_swap, args=(rendezvous,), nprocs=2)

    def test_sync_commit_preserves_route_outputs_and_count_identity(self):
        addresses = {k: v.data_ptr() for k, v in vars(self.meta).items()}
        self.assertTrue(self.ctrl._issue_swap(self.plan))
        self.assertFalse(self.executor.busy)
        expected = torch.tensor([[0, 1, 2, 3], [3, 2, 0, 1]])
        for name in ('physical_to_logical_map', 'physical_to_logical_map_cpu'):
            torch.testing.assert_close(getattr(self.meta, name), expected)
        inv = expected.argsort(dim=1)
        for name in ('logical_to_all_physical_map', 'logical_to_all_physical_map_cpu'):
            torch.testing.assert_close(getattr(self.meta, name)[:, :, 0], inv)
            self.assertTrue(getattr(self.meta, name)[:, :, 1:].eq(-1).all())
        torch.testing.assert_close(self.meta.logical_to_rank_dispatch_physical_map, inv)
        self.assertEqual(addresses, {k: v.data_ptr() for k, v in vars(self.meta).items()})
        torch.testing.assert_close(self.weights[inv[1], 0], torch.arange(4).float())
        torch.testing.assert_close(self.scales[inv[1], 0], torch.arange(4).float() + 10)
        self.assertEqual(self.ctrl.load.tolist(), [[1, 2, 3, 4], [13, 12, 10, 11]])
        self.ctrl.finish_pending_migration()
        self.assertEqual(self.ctrl.total_swaps, 2)

    def test_async_staging_defers_install_until_agreed_boundary(self):
        self.executor.async_migration = True
        ipc = self.executor.ipc = Mock()
        ticket = object()
        ipc.stage.return_value = ticket
        ipc.install.return_value = self.plan
        self.assertTrue(self.ctrl._issue_swap(self.plan))
        self.assertIsNone(self.executor.try_finish())
        with self.assertRaises(RuntimeError):
            self.executor.begin(self.plan)
        ipc.install.assert_not_called()
        # Counts for the intervening forward are still in the old slots.
        self.ctrl.load[1, 2] += 5
        self.meta.logical_to_rank_dispatch_physical_map = None
        torch.testing.assert_close(self.meta.physical_to_logical_map_cpu, self.mapping)
        self.ctrl._forward_id = 32
        self.ctrl._prewarmed = self.ctrl._calib_done = self.ctrl._ready = True
        self.ctrl._steps_since_last_check = 0
        self.ctrl._effective_sync_window = 16
        self.ctrl.cfg = SimpleNamespace(always_record=False)
        decode = SimpleNamespace(is_idle=lambda: False, is_extend=lambda: False)
        batch = SimpleNamespace(forward_mode=decode)
        self.ctrl.on_forward_pass_start(batch)
        self.ctrl.on_forward_pass_end(batch)
        ipc.install.assert_called_once_with(ticket)
        self.assertEqual(self.ctrl.load[1].tolist(), [18, 12, 10, 11])
        self.assertFalse(self.executor.busy)

    def test_commit_carries_both_count_windows_through_a_slot_cycle(self):
        ctrl = self.ctrl
        ctrl._padded_load = torch.tensor([[4, 4, 4, 4], [12, 12, 16, 12]])
        ctrl._padding_work = PaddingWorkAccumulator(ctrl.load, 4, replicated_routes=False)
        self.executor.async_migration = True
        ipc = self.executor.ipc = Mock()
        ipc.install.return_value = self.plan
        self.assertTrue(ctrl._issue_swap(self.plan))

        # The forward overlapping the transfer still used old slots 0 and 2.
        ctrl._padding_work.current[1] = torch.tensor([1, 0, 5, 0])
        ctrl._padding_work.finish_forward(valid_tokens=6)
        ctrl._unflushed_samples = True
        ctrl.finish_pending_migration()
        torch.testing.assert_close(ctrl.load[1], torch.tensor([18, 13, 10, 11]))
        torch.testing.assert_close(ctrl._padded_load[1], torch.tensor([24, 16, 12, 12]))
        self.assertEqual(self.meta.physical_to_logical_map[1].tolist(), [3, 2, 0, 1])
        # Reading or draining a second time must not double count this forward.
        raw, padded = ctrl._load_snapshot()
        self.assertEqual((raw[1].sum().item(), padded[1].sum().item()), (52, 64))

    def test_one_peer_over_budget_skips_before_gpu_allocation(self):
        transport = object.__new__(_IpcMigration)
        transport.cap = 256
        transport.describe = Mock(return_value=(b"plan", [], [], 64))
        transport.gather = Mock(return_value=[(None, b"plan", 64), (None, b"plan", 320)])
        self.assertIsNone(transport.stage(self.plan, {}))

    def test_diagnostic_digest_includes_noncontiguous_scale_bytes(self):
        scale = torch.arange(12, dtype=torch.int32).reshape(3, 4).T
        self.assertFalse(scale.is_contiguous())
        self.assertEqual(_tensor_digest(scale), _tensor_digest(scale.contiguous()))
        changed = scale.contiguous()
        changed[0, 0] += 1
        self.assertNotEqual(_tensor_digest(scale), _tensor_digest(changed))

    def test_peer_transfer_error_blocks_all_live_writes(self):
        transport = object.__new__(_IpcMigration)
        transport.device = 0
        transport.gather = Mock(return_value=[None, "peer transfer failed"])
        destination = Mock()
        pending = SimpleNamespace(stage_error=None, done=Mock(), receives=[(destination, 0)])
        with patch.object(torch.cuda, 'synchronize'), self.assertRaisesRegex(RuntimeError, "before commit"):
            transport.install(pending)
        pending.done.synchronize.assert_called_once()
        destination.copy_.assert_not_called()


if __name__ == '__main__':
    unittest.main()
