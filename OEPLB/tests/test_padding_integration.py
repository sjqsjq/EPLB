"""Controller regressions from live routing callbacks through placement planning."""

from contextlib import ExitStack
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
from src.config import PBOEPLBConfig
from src.controller import PBOEPLBController


def cpu_factory(factory):
    def allocate(*args, **kwargs):
        kwargs["device"] = "cpu"
        return factory(*args, **kwargs)
    return allocate


def make_controller(rank, world, source, *, window=16, interval=1, minimum=1, aero=False):
    config = PBOEPLBConfig(
        enable_aero=aero, regular_window=window, recovery_window=max(1, window // 2),
        padding_mode="raw" if source == "raw" else "padded",
        sync_window=window, warmup_forwards=1, sample_interval=interval,
        min_prefill_tokens=minimum, min_record_tokens=1, max_total_ops=1, min_swap_ops=1,
    )
    mapping = torch.arange(6, dtype=torch.int64)[None, :]
    metadata = SimpleNamespace(
        num_layers=1, num_physical_experts=6, num_logical_experts=6, ep_size=world,
        num_local_physical_experts=6 // world, physical_to_logical_map=mapping,
    )
    runner = SimpleNamespace(server_args=SimpleNamespace(dp_size=world), moe_ep_rank=rank)
    if aero:
        metadata.physical_to_logical_map_cpu = mapping.clone()
        metadata.logical_to_all_physical_map_cpu = mapping.unsqueeze(-1).clone()
        metadata.logical_to_all_physical_map = mapping.unsqueeze(-1).clone()
        metadata.logical_to_rank_dispatch_physical_map = mapping.clone()
    alignment = (source, 4 if source == "fixed" else None, source == "dynamic")
    # Replace hardware discovery/allocation; the collector and planner execute
    # with real tensors. The two-rank case uses the actual Gloo process group.
    with ExitStack() as inputs:
        if aero:
            ipc = inputs.enter_context(patch('src.async_swapper._IpcMigration')).return_value
            ipc.stage.side_effect = lambda plan, weights: plan
            ipc.install.side_effect = lambda plan: plan
        inputs.enter_context(patch.object(PBOEPLBController, "_fetch_metadata", return_value=metadata))
        inputs.enter_context(patch("src.controller.resolve_padding_alignment", return_value=alignment))
        inputs.enter_context(patch.object(torch, "zeros", cpu_factory(torch.zeros)))
        inputs.enter_context(patch.object(torch, "ones", cpu_factory(torch.ones)))
        if world > 1:
            group_module = SimpleNamespace(get_world_group=lambda: SimpleNamespace(cpu_group=dist.group.WORLD))
            inputs.enter_context(patch.dict(sys.modules, {"sglang.srt.distributed.parallel_state": group_module}))
        controller = PBOEPLBController(config, runner)
    controller._fetch_metadata = lambda: metadata
    controller._prewarmed = True
    # Intercept the transport after the real planner chooses its swap.
    if aero:
        controller.async_executor._get_routed_weights = lambda: {}
    else:
        controller._issue_swap = Mock()
    return controller


def run_forward(ctrl, phase, ids, *, valid=None, prefill_prefix=None, block=None):
    mode = SimpleNamespace(is_extend=lambda: phase in ("prefill", "mixed"),
                           is_mixed=lambda: phase == "mixed", is_idle=lambda: phase == "idle")
    batch = SimpleNamespace(forward_mode=mode, is_extend_in_batch=mode.is_extend(),
                            num_token_non_padded_cpu=len(ids) if valid is None else valid,
                            pb_prefill_token_count=prefill_prefix)
    ctrl.on_forward_pass_start(batch)
    eager = ctrl.requires_eager_routing
    if len(ids):
        ctrl.record_next_layer(torch.tensor(ids, dtype=torch.int64).reshape(-1, 1), layer_id=0)
        if block is not None:
            ctrl.record_padding_block(None, block)
    ctrl.on_forward_pass_end(batch)
    return eager


def exercise_distributed_planner(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        check = unittest.TestCase()
        # Two different routing footprints. F1 visits four experts, F2 visits
        # four. F1+F2 raw rank loads are (11,9), padded rank loads are (12,20).
        first = [0, 0, 0, 0, 3, 4, 4, 5]
        second = [1, 1, 1, 1, 2, 2, 2, 3, 3, 5, 5, 5]
        for source, minimum, expected_pair in [
            ("raw", 1, (2, 4)), ("fixed", 1, (3, 0)), ("fixed", 21, None),
        ]:
            ctrl = make_controller(rank, 2, source, window=2, minimum=minimum)
            run_forward(ctrl, "idle", [])
            run_forward(ctrl, "prefill", first[rank::2])
            raw, work = ctrl._load_snapshot()
            raw_first = torch.tensor([[4, 0, 0, 1, 2, 1]])
            aligned_first = torch.tensor([[4, 0, 0, 4, 4, 4]])
            torch.testing.assert_close(raw, raw_first)
            torch.testing.assert_close(work, raw_first if source == "raw" else aligned_first)
            run_forward(ctrl, "prefill", second[rank::2])
            check.assertEqual(ctrl.window_count, 1)
            if expected_pair is None:
                # Work sums to 32, but just 20 observations met the raw sample gate.
                ctrl._issue_swap.assert_not_called()
            else:
                ctrl._issue_swap.assert_called_once()
                plan = ctrl._issue_swap.call_args.args[0]
                check.assertEqual([(op.phys_slot_a, op.phys_slot_b) for op in plan], [expected_pair])
                check.assertEqual(ctrl._issue_swap.call_args.kwargs["global_tokens"], 20)
            if source == "fixed":
                next_raw, next_work = ctrl._load_snapshot()
                torch.testing.assert_close(next_raw, torch.zeros_like(next_raw))
                torch.testing.assert_close(next_work, torch.zeros_like(next_work))
    finally:
        dist.destroy_process_group()


def exercise_aero(rank, rendezvous):
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        check = unittest.TestCase()
        ctrl = make_controller(rank, 2, 'fixed', window=4, aero=True)
        meta = ctrl._meta
        # Per pass: 5,5,1,1,0,0 tokens -> 8,8,4,4,0,0 rows. Swapping
        # slots 0 and 4 balances both GPUs. Only CUDA IPC is mocked.
        def prefill():
            slots = meta.logical_to_rank_dispatch_physical_map[0]
            ids = slots[[0] * 5 + [1] * 5 + [2, 3]].tolist()
            return run_forward(ctrl, 'prefill', ids[rank::2])

        for _ in range(4):
            prefill()
        check.assertTrue(ctrl.async_executor.busy)
        check.assertEqual(meta.physical_to_logical_map.tolist(), [[0, 1, 2, 3, 4, 5]])
        prefill()
        check.assertFalse(ctrl.async_executor.busy)
        check.assertEqual(meta.physical_to_logical_map.tolist(), [[4, 1, 2, 3, 0, 5]])
        check.assertEqual(ctrl._padded_load.tolist(), [[0, 8, 4, 4, 8, 0]])
        for _ in range(11):
            prefill()
        check.assertEqual(ctrl._aero.state, 'QUIET')
        check.assertEqual(ctrl.total_swaps, 1)
        check.assertEqual(sum(prefill() for _ in range(4)), 1)
        for _ in range(4):
            run_forward(ctrl, 'decode', [1, 1])
        check.assertEqual(ctrl._aero.state, 'TRACK')
        check.assertEqual(ctrl.window_count, 6)
        ctrl.async_executor.ipc.stage.assert_called_once()
    finally:
        dist.destroy_process_group()


class PaddingIntegrationTest(unittest.TestCase):
    def test_aero_entrypoint(self):
        cfg = PBOEPLBConfig.from_server_args(SimpleNamespace(enable_aero=True))
        self.assertTrue(cfg.enabled and cfg.async_migration)
        self.assertEqual(cfg.padding_mode, 'padded')
        with self.assertRaises(ValueError):
            PBOEPLBConfig(enable_aero=True, padding_mode='raw')

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), 'requires Gloo')
    def test_aero_across_placement_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(exercise_aero,
                                        args=((Path(tmp) / 'rendezvous').as_uri(),), nprocs=2)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_real_planner_receives_correct_metric_and_raw_sample_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(exercise_distributed_planner,
                                        args=((Path(tmp) / "rendezvous").as_uri(),), nprocs=2)

    def test_mixed_prefill_prefix_and_dynamic_tiles(self):
        ctrl = make_controller(0, 1, "dynamic")
        self.assertTrue(run_forward(ctrl, "mixed", [0, 0, -1, 5, 5, 5], valid=5,
                                    prefill_prefix=3, block=8))
        self.assertFalse(run_forward(ctrl, "decode", [4, 4], block=32))
        self.assertTrue(run_forward(ctrl, "prefill", [1, 1, 5], valid=2, block=4))
        self.assertFalse(ctrl.requires_eager_routing)
        raw, work = ctrl._load_snapshot()
        torch.testing.assert_close(raw, torch.tensor([[2, 2, 0, 0, 0, 0]]))
        torch.testing.assert_close(work, torch.tensor([[8, 4, 0, 0, 0, 0]]))

    def test_rotation_can_sample_prefill_at_both_forward_parities(self):
        ctrl = make_controller(0, 1, "dynamic", interval=2)
        flags = [run_forward(ctrl, phase, [expert], block=4)
                 for expert, phase in enumerate(("prefill", "decode", "decode", "prefill"))]
        self.assertEqual(flags, [True, False, False, True])
        raw, work = ctrl._load_snapshot()
        torch.testing.assert_close(raw, torch.tensor([[1, 0, 0, 1, 0, 0]]))
        torch.testing.assert_close(work, torch.tensor([[4, 0, 0, 4, 0, 0]]))
