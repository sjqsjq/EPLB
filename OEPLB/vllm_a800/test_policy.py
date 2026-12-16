"""CPU-only checks for the vLLM adapter. No vLLM, checkpoint, or GPU required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from OEPLB.src.paper_scheduler import PaperScheduler
from OEPLB.vllm_a800.policy import aggregate, plan_window, prompt_mask, sample_turn
from OEPLB.vllm_a800.runtime import Runtime, count_mixed, observe_triton


class SamplingTest(unittest.TestCase):
    def test_mask_distinguishes_prompt_chunk_from_decode(self):
        self.assertEqual(prompt_mask([], [], []), (0, None))
        self.assertEqual(prompt_mask([1, 1], [5, 6], [5, 4]), (0, None))
        self.assertEqual(prompt_mask([3, 2], [0, 7], [12, 9]), (5, None))
        # A decode, a chunk, a zero-length request, and a request whose
        # scheduled rows cross its final prompt-token boundary.
        n, mask = prompt_mask([1, 3, 0, 4], [8, 1, 0, 7], [7, 10, 1, 9])
        self.assertEqual(n, 5)
        np.testing.assert_array_equal(mask, [0, 1, 1, 1, 1, 1, 0, 0])
        for args in [([1], [1, 2], [1]), ([-1], [0], [0]), ([1], [0], [-1])]:
            with self.assertRaises(ValueError):
                prompt_mask(*args)

    def test_quiet_sampling_rotates_within_each_group(self):
        self.assertEqual([i for i in range(32) if sample_turn(i, 4)],
                         [0, 5, 10, 15, 16, 21, 26, 31])
        self.assertTrue(all(sample_turn(i, 1) for i in range(32)))

    def test_count_mixed_repeated_ids_multiple_experts_and_empty(self):
        # Per token top-k is distinct; different tokens may share experts.
        ids = torch.tensor([[1, 6, 7], [2, 4, 5], [7, 0, 6], [3, 4, 5]],
                           dtype=torch.int32)
        target = torch.zeros(8, dtype=torch.int32)
        selected = torch.tensor([1, 0, 1, 0], dtype=target.dtype)
        count_mixed(target, ids, selected)
        self.assertEqual(target.tolist(), [1, 1, 0, 0, 0, 0, 2, 2])
        count_mixed(target, ids, torch.zeros_like(selected))
        count_mixed(target, ids[:0], selected[:0])
        self.assertEqual(target.sum().item(), 6)
        count_mixed(target, ids, 1 - selected)
        self.assertEqual(target.tolist(), [1, 1, 1, 1, 2, 2, 2, 2])

    def test_native_count_switch_and_mixed_hook(self):
        rt = Runtime.__new__(Runtime)
        rt.counts = torch.zeros(2, 128, dtype=torch.int32)
        rt.step, rt.min_tokens, rt.layers = 0, 2, 2
        rt.schedule = PaperScheduler(8)
        rt.state = SimpleNamespace(should_record_tensor=torch.tensor(False))
        rt.native_record = False
        rt.begin([4], [0], [4])
        self.assertTrue(rt.record and rt.state.should_record_tensor.item())
        rt.begin([1, 2, 1], [5, 0, 9], [3, 2, 5])
        self.assertTrue(rt.record)
        self.assertFalse(rt.state.should_record_tensor.item())
        ids = torch.arange(32, dtype=torch.int32).view(4, 8)
        for shift, block in [(0, 64), (64, 128)]:
            rt.observe(ids + shift, block, 4, 8, 128, torch.arange(128))
        expected = torch.zeros_like(rt.counts)
        expected[0, 8:24] = 1
        expected[1, 72:88] = 1
        self.assertTrue(torch.equal(rt.counts, expected))
        self.assertEqual(rt.blocks, [64, 128])
        with self.assertRaises(RuntimeError):
            rt.observe(ids, 64, 4, 8, 128, torch.arange(128))
        rt.begin([1, 1], [7, 0], [7, 1])  # Only one prompt token.
        self.assertFalse(rt.record)
        rt.begin([2], [1], [3])
        self.assertTrue(rt.native_record)
        rt.begin([1], [3], [3])
        self.assertFalse(rt.record or rt.native_record)


class HookTest(unittest.TestCase):
    def test_both_triton_bindings_receive_live_tile_and_restore_on_error(self):
        calls = []

        def original(*args, **kwargs):
            return args, kwargs

        prefix = "vllm.model_executor.layers.fused_moe."
        modules = {prefix + suffix: SimpleNamespace(_prepare_expert_assignment=original)
                   for suffix in ("fused_moe", "experts.triton_moe")}
        ids, mapping = torch.tensor([[0, 1]]), torch.arange(128)
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                with observe_triton(lambda *args: calls.append(args)):
                    for mod, block in zip(modules.values(), (32, 128)):
                        args = (ids, {"BLOCK_SIZE_M": block}, 1, 2, 128, mapping)
                        got = mod._prepare_expert_assignment(*args, ignore_invalid_experts=True)
                        self.assertEqual(got, (args, {"ignore_invalid_experts": True}))
                    raise RuntimeError("forward failed")
            for mod in modules.values():
                self.assertIs(mod._prepare_expert_assignment, original)
        self.assertEqual(calls, [(ids, b, 1, 2, 128, mapping) for b in (32, 128)])


class WindowTest(unittest.TestCase):
    def test_per_forward_alignment_and_non_self_inverse_remapping(self):
        initial = np.tile(np.arange(4), (2, 1))
        current = np.array([[2, 0, 3, 1], [1, 2, 0, 3]])
        counts = np.array([[[3, 3, 1, 1], [4, 0, 2, 2]],
                           [[1, 0, 2, 3], [2, 1, 0, 3]]])
        raw, padded, blocks = aggregate(counts, [[2, 4], [4, 2]], [initial, current],
                                        current, [4, 3], 2)
        np.testing.assert_array_equal(raw, [[3, 6, 2, 3], [4, 2, 3, 5]])
        np.testing.assert_array_equal(padded, [[6, 4, 6, 8], [2, 6, 4, 8]])
        np.testing.assert_array_equal(blocks, [2, 2])
        # A placement change at evaluation must not change logical demand.
        raw2, prev, _ = aggregate(counts, [[2, 4], [4, 2]], [initial, current],
                                  initial, [4, 3], 2)
        np.testing.assert_array_equal(raw2, raw)
        np.testing.assert_array_equal(np.take_along_axis(prev, current, 1), padded)

    def test_empty_window_and_validation(self):
        mapping = np.arange(4)[None, :]
        raw, work, b = aggregate(np.empty((0, 1, 4), dtype=int), [], [], mapping, [], 2)
        np.testing.assert_array_equal(raw, np.zeros_like(mapping))
        np.testing.assert_array_equal(work, raw)
        np.testing.assert_array_equal(b, [1])
        info, plan = plan_window(PaperScheduler(2), mapping, raw, work, b, 0, 2, 1)
        self.assertEqual((info["state"], info["searched"], plan), ("TRACK", False, None))
        # Simulate summing identical TP8 routing histograms instead of
        # retaining each executing owner's physical slots once.
        for row in ([8, 8, 0, 0], [1, 0, 0, 0], [2, 1, -1, 0]):
            with self.assertRaises(RuntimeError):
                aggregate([[row]], [[128]], [mapping], mapping, [1], 2)
        for blocks, history in [([[0]], [mapping]), ([[128]], []), ([], [mapping])]:
            with self.assertRaises(ValueError):
                aggregate([[[1, 1, 0, 0]]], blocks, history, mapping, [1], 2)

    def test_adaptive_window_plans_and_preserves_map(self):
        schedule = PaperScheduler(8)
        mapping = np.arange(128)[None, ::-1]
        original = mapping.copy()
        balanced = np.full((1, 128), 128)
        for state in ("TRACK", "TRACK", "TRACK", "QUIET"):
            info, plan = plan_window(schedule, mapping, balanced, balanced, [128], 2, 8, 1)
            self.assertEqual((info["state"], plan), (state, None))
        self.assertEqual(info["next_interval"], 4)
        # Concentrate demand on one GPU. The reversed mapping forces a
        # real logical-to-physical projection during the quality check.
        work = balanced.copy()
        work[0, :16] *= 4
        logical = np.take_along_axis(work, np.argsort(mapping, axis=1), axis=1)
        info, plan = plan_window(schedule, mapping, logical, work, [128], 2, 8, 1)
        self.assertEqual((info["state"], info["next_interval"], info["next_window"]),
                         ("RECOVER", 1, 8))
        self.assertEqual((info["steps"], info["planned"], info["changed_slots"]), (1, 1, 2))
        self.assertLess(info["simulated_worst_ratio"], info["worst_ratio"])
        np.testing.assert_array_equal(mapping, original)
        np.testing.assert_array_equal(np.sort(plan.placement, axis=1), np.arange(128)[None, :])
        # A tied maximum cannot improve with a single pair exchange.
        work[0, 16:32] *= 4
        info, plan = plan_window(schedule, mapping, work[:, ::-1], work, [128], 2, 8, 1)
        self.assertTrue(info["searched"])
        self.assertEqual((info["planned"], len(plan.swaps)), (0, 0))


if __name__ == "__main__":
    unittest.main()
