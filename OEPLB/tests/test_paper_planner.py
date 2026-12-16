"""Check the AERO planner against fixed placements, without a GPU or SGLang."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_planner import build_swap_plan, compute_headroom


def identity(rows):
    return np.tile(np.arange(len(rows[0])), (len(rows), 1))


class PaperPlannerTest(unittest.TestCase):
    def test_heaviest_expert_bound_fractional_mean_and_normalization(self):
        # The skewed first layer has no movable bottleneck. The second
        # layer contributes all of the headroom, but not all of the work.
        rows = [[30, 0, 1, 1], [8, 8, 3, 0], [0, 0, 0, 0]]
        stats = compute_headroom(rows, 2, 1)
        np.testing.assert_array_equal(stats.lower_bounds, [30, 9.5, 0])
        np.testing.assert_array_equal(stats.delta, [0, 6.5, 0])
        np.testing.assert_array_equal(stats.remaining_blocks, [0, 6, 0])
        np.testing.assert_array_equal(stats.eligible, [False, True, False])
        self.assertAlmostEqual(stats.normalized, 6.5 / 51)
        self.assertEqual(compute_headroom([rows[-1]], 2, 1).normalized, 0)

    def test_one_block_tolerance_and_layer_specific_alignment(self):
        rows = [[4, 4, 4, 0, 0, 0]] * 2
        # Delta=6 rows gives one full block at b=4 and three at b=2.
        result = build_swap_plan(rows, identity(rows), 2, [4, 2])
        self.assertEqual([op.layer_id for op in result.swaps], [1])
        self.assertEqual(result.steps, 1)

    def test_rank_by_skew_not_absolute_headroom_and_rerank(self):
        # The first layer has less headroom (12 vs 20) but higher skew.
        rows = [[8, 8, 8, 0, 0, 0], [20, 20, 10, 10, 0, 0]]
        result = build_swap_plan(rows, identity(rows), 2, 1, budget=2)
        self.assertEqual([op.layer_id for op in result.swaps], [0, 1])

    def test_target_half_the_gap_only_if_the_heaviest_exceeds_it(self):
        rows = [[9, 4, 2, 0, 5, 2]]
        result = build_swap_plan(rows, identity(rows), 2, 1)
        # Gap=8: the 9-row expert would overshoot, but 4 balances the pair.
        self.assertEqual([(s.phys_slot_a, s.phys_slot_b) for s in result.swaps], [(1, 3)])
        rows = [[8, 4, 2, 0, 3, 3]]
        result = build_swap_plan(rows, identity(rows), 2, 1)
        # At equality the direct transfer is checked, rejected (same peak),
        # and no second candidate is tested for the same pair.
        self.assertEqual((result.checks, result.swaps), (1, []))

    def test_failed_search_consumes_a_step_and_cannot_move_a_tied_peak(self):
        rows = [[8, 8, 8, 8, 0, 0], [7, 7, 5, 5, 5, 5]]
        result = build_swap_plan(rows, identity(rows), 3, 1, budget=1)
        self.assertEqual((result.steps, result.swaps), (1, []))
        result = build_swap_plan(rows, identity(rows), 3, 1, budget=2)
        self.assertEqual([op.layer_id for op in result.swaps], [1])

    def test_exactly_one_block_gain_is_enough_even_at_small_relative_gain(self):
        rows = [[10000, 10000, 9997, 9999]]
        result = build_swap_plan(rows, identity(rows), 2, 1)
        self.assertEqual(len(result.swaps), 1)
        self.assertEqual(np.array(rows)[0, result.placement[0]].reshape(2, 2).sum(1).max(), 19999)

    def test_ordered_plan_reuses_slots_and_preserves_logical_identity(self):
        rows = np.array([[8, 5, 3, 3, 14, 14, 8, 5, 8]])
        mapping = identity(rows)[:, ::-1]
        original = rows.copy(), mapping.copy()
        result = build_swap_plan(rows, mapping, 3, 1)
        np.testing.assert_array_equal(rows, original[0])
        np.testing.assert_array_equal(mapping, original[1])
        self.assertEqual(len(result.swaps), 3)
        self.assertEqual(result.swaps[1].phys_slot_b, result.swaps[2].phys_slot_a)
        for op in result.swaps:
            a, b = op.phys_slot_a, op.phys_slot_b
            self.assertEqual((mapping[0, a], mapping[0, b]), (op.logical_a, op.logical_b))
            peak = rows.reshape(3, 3).sum(1).max()
            rows[0, [a, b]] = rows[0, [b, a]]
            mapping[0, [a, b]] = mapping[0, [b, a]]
            self.assertLess(rows.reshape(3, 3).sum(1).max(), peak)
        np.testing.assert_array_equal(mapping, result.placement)

    def test_rejects_duplicate_experts_and_invalid_geometry(self):
        with self.assertRaises(ValueError):
            build_swap_plan([[1, 2]], [[1, 1]], 2, 1)
        with self.assertRaises(ValueError):
            compute_headroom([[1, 2]], 3, 1)
        with self.assertRaises(ValueError):
            compute_headroom([[1, 2]], 2, 0)
