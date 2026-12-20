"""Run on one CUDA node with the target SGLang environment.

    torchrun --standalone --nproc-per-node=2 OEPLB/tests/test_async_swap_cuda.py

Use four or more ranks to include EP workers without local swaps. The test
checks values and ordering. CUDA stream overlap is a profiling measurement.
"""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
@unittest.skipUnless(int(os.environ.get("WORLD_SIZE", 1)) >= 2, "launch with torchrun")
class AsyncSwapCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.distributed import parallel_state

        cls.rank = int(os.environ["RANK"])
        cls.world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        # SGLang 1.0.1 resolves widths before process-group construction.
        modern_model = os.getenv("B300_MODERN_IPC_MODEL")
        if modern_model:
            from sglang.srt.runtime_context import SpawnRanks, publish
            from sglang.srt.server_args import ServerArgs
            args = ServerArgs(model_path=modern_model, tp_size=cls.world, ep_size=cls.world,
                              attn_dp_size=cls.world, moe_a2a_backend="deepep",
                              deepep_mode="normal", disable_shared_experts_fusion=True,
                              disable_prefill_cuda_graph=True, disable_decode_cuda_graph=True)
            args.resolve_once()
            publish(args, role="scheduler", ranks=SpawnRanks(world_rank=cls.rank, gpu_id=local_rank))
        parallel_state.init_distributed_environment(
            world_size=cls.world, rank=cls.rank, local_rank=local_rank,
            backend="nccl", timeout=120,
        )
        cls.addClassCleanup(parallel_state.destroy_distributed_environment)
        if modern_model:
            parallel_state.initialize_model_parallel()
        else:
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=cls.world, expert_model_parallel_size=cls.world
            )
        cls.addClassCleanup(parallel_state.destroy_model_parallel)
        cls.cpu_group = parallel_state.get_moe_ep_group().cpu_group

    def test_transaction_uses_old_weights_until_commit(self):
        # Exercise the editable distribution source, independent of which
        # pb_oeplb version is currently installed in site-packages.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        self.addCleanup(sys.path.pop, 0)
        from src.async_swapper import AsyncSwapExecutor
        from src.rebalancer import SwapOp

        slots_per_rank = 2
        rows, columns = 257, 129
        device = torch.device("cuda", torch.cuda.current_device())
        positions = torch.arange(rows * columns, device=device).reshape(rows, columns)
        pattern = (positions % 17).half() / 32
        original = list(range(self.world * slots_per_rank))
        local_start = self.rank * slots_per_rank
        local = original[local_start:local_start + slots_per_rank]
        weights = torch.stack([pattern + expert for expert in local])
        scale_pattern = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
        scales = torch.stack([scale_pattern + expert + 1 for expert in local]).transpose(1, 2)
        self.assertFalse(scales[0].is_contiguous())
        model = SimpleNamespace(routed_experts_weights_of_layer={0: [weights, scales]})
        runner = SimpleNamespace(model=model, server_args=SimpleNamespace(nnodes=1))
        addresses = weights.data_ptr(), scales.data_ptr()
        executor = AsyncSwapExecutor(
            runner, self.rank, slots_per_rank, async_migration=True,
            max_staging_bytes=8 * 1024**2,
        )
        # Two cross-rank swaps involving the same physical slot produce a
        # three-cycle. Its final movement includes one same-rank transfer.
        pairs = [(0, 2), (2, 1)]
        foreground = torch.cuda.Stream()
        foreground.wait_stream(torch.cuda.current_stream())

        def make_plan(mapping, edges):
            plan, result = [], list(mapping)
            for a, b in edges:
                plan.append(SwapOp(0, a, b, a // slots_per_rank, b // slots_per_rank,
                                   result[a], result[b], 0.0))
                result[a], result[b] = result[b], result[a]
            return plan, result

        def assert_payload(mapping):
            for i, expert in enumerate(mapping[local_start:local_start + slots_per_rank]):
                torch.testing.assert_close(weights[i], pattern + expert, rtol=0, atol=0)
                torch.testing.assert_close(
                    scales[i], (scale_pattern + expert + 1).T, rtol=0, atol=0
                )
            self.assertEqual((weights.data_ptr(), scales.data_ptr()), addresses)

        with torch.cuda.stream(foreground), torch.inference_mode():
            inputs = torch.ones((columns, 1), dtype=weights.dtype, device=device)
            mapping = original
            for step, edges in enumerate((pairs, list(reversed(pairs)))):
                plan, expected = make_plan(mapping, edges)
                before = (weights @ inputs) * scales[:, 0, 0, None, None]
                with torch.cuda.nvtx.range("migration-stage"):
                    self.assertTrue(executor.begin(plan))
                self.assertTrue(executor.busy)
                # The model worker continues reading the live weights and
                # running an inference collective before the joint commit.
                with torch.cuda.nvtx.range("old-layout-forward"):
                    while_pending = (weights @ inputs) * scales[:, 0, 0, None, None]
                    checksum = torch.ones((), device=device)
                    dist.all_reduce(checksum)
                self.assertEqual(checksum.item(), self.world)
                torch.testing.assert_close(while_pending, before, rtol=0, atol=0)
                assert_payload(mapping)
                old_layout_read = (weights @ inputs) * scales[:, 0, 0, None, None]
                if step == 1:
                    with torch.cuda.nvtx.range("migration-commit"):
                        completed = executor.try_finish(force_wait=True)
                else:
                    completed = executor.try_finish()
                voted = [None] * self.world
                dist.all_gather_object(voted, completed is not None, group=self.cpu_group)
                self.assertTrue(all(v == voted[0] for v in voted))
                if completed is None:
                    self.assertTrue(executor.busy)
                    assert_payload(mapping)
                    with torch.cuda.nvtx.range("migration-commit"):
                        completed = executor.try_finish(force_wait=True)
                self.assertEqual(completed, plan)
                torch.testing.assert_close(old_layout_read, before, rtol=0, atol=0)
                self.assertFalse(executor.busy)
                assert_payload(expected)
                mapping = expected
            self.assertEqual(mapping, original)

            # Only participating ranks exceed the limit; all ranks should
            # agree to skip before writing any live weights.
            limited = AsyncSwapExecutor(
                runner, self.rank, slots_per_rank, async_migration=True,
                max_staging_bytes=256,
            )
            plan, _ = make_plan(mapping, pairs)
            self.assertFalse(limited.begin(plan))
            self.assertFalse(limited.busy)
            assert_payload(original)

            # A planner disagreement must fail on every rank before any
            # buffer is exported or the current layout is modified.
            inconsistent = plan if self.rank == 0 else list(reversed(plan))
            with self.assertRaisesRegex(ValueError, "disagree"):
                executor.begin(inconsistent)
            self.assertFalse(executor.busy)
            assert_payload(original)


if __name__ == "__main__":
    unittest.main()
