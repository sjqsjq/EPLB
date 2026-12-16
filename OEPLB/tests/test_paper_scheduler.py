import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paper_scheduler import PaperScheduler


class PaperSchedulerTest(unittest.TestCase):
    base = [[100, 0]]
    shift = [[0, 100]]

    def setUp(self):
        self.scheduler = PaperScheduler(num_gpus=8)

    def advance(self, counts=base, headroom=0, samples=2, pending=False):
        return self.scheduler.evaluate(counts, headroom, samples, pending)

    def enter_quiet(self):
        first = self.advance()
        self.assertIsNone(first.demand_change)
        for _ in range(2):
            self.assertEqual(self.advance().state, "TRACK")
        self.assertEqual(self.advance().state, "QUIET")
        self.assertEqual((self.scheduler.sample_interval, self.scheduler.window_size), (4, 16))

    def test_tracks_logical_token_shares_before_smoothing(self):
        self.advance([[10000, 0], [9, 0], [0, 0]])
        moved = self.advance([[0, 1], [1, 0], [0, 7]])
        # Two comparable layers, one orthogonal and one unchanged. Volume
        # does not affect their relative weight or the weight of each window.
        self.assertAlmostEqual(moved.demand_change, 0.5)
        repeated = self.advance([[0, 1], [0, 0], [0, 7]])
        self.assertAlmostEqual(repeated.demand_change, (1 - 1 / math.sqrt(2)) / 2)
        self.assertEqual(self.advance([[0, 0], [9, 0], [0, 0]]).demand_change, 0)

    def test_one_nonempty_sample_breaks_stability_streak(self):
        for _ in range(3):
            self.advance()
        self.advance(samples=1)
        self.assertEqual([self.advance().state for _ in range(3)], ["TRACK", "TRACK", "QUIET"])

    def test_pending_migration_postpones_quiet_and_blocks_search(self):
        for _ in range(3):
            self.advance()
        self.assertEqual(self.advance(pending=True).state, "TRACK")
        self.assertEqual(self.advance().state, "QUIET")
        decision = self.advance(self.shift, 0.1, pending=True)
        self.assertEqual(decision.state, "RECOVER")
        self.assertFalse(decision.should_plan)

    def test_headroom_hysteresis_and_search_boundary(self):
        self.assertTrue(self.advance(headroom=0.05 / 8).should_plan)
        for _ in range(3):
            self.advance()
        middle = self.advance(headroom=0.05 / 8)
        self.assertEqual(middle.state, "QUIET")
        self.assertFalse(middle.should_plan)
        high = self.advance(headroom=0.10 / 8)
        self.assertEqual(high.state, "TRACK")
        self.assertTrue(high.should_plan)

    def test_shift_alone_resumes_sampling_without_recovery(self):
        self.enter_quiet()
        decision = self.advance(self.shift)
        self.assertEqual(decision.state, "TRACK")
        self.assertFalse(decision.should_plan)
        self.assertEqual((self.scheduler.sample_interval, self.scheduler.window_size), (1, 16))

    def test_joint_signal_from_quiet_and_comparable_recovery_windows(self):
        self.enter_quiet()
        decision = self.advance(self.shift, 0.10 / 8)
        self.assertTrue(decision.should_plan)
        self.assertEqual(decision.state, "RECOVER")
        self.assertEqual((self.scheduler.sample_interval, self.scheduler.window_size), (1, 8))
        # A change alone advances recovery; a renewed joint signal restarts it.
        self.assertEqual(self.advance(self.base, samples=1).state, "RECOVER")
        self.assertEqual(self.advance(self.shift, 0.1).state, "RECOVER")
        self.assertEqual(self.advance(self.base, samples=1).state, "RECOVER")
        self.assertEqual(self.advance(self.base, samples=1).state, "TRACK")

    def test_new_layer_cannot_confirm_recovery(self):
        self.advance([[10, 0], [0, 0]])
        changed = [[0, 10], [0, 0]]
        self.assertEqual(self.advance(changed, 0.1).state, "RECOVER")
        self.assertEqual(self.advance(changed).state, "RECOVER")
        fresh = [[0, 0], [0, 1]]
        self.assertIsNone(self.advance(fresh).demand_change)
        self.assertEqual(self.advance(fresh, 0.1).state, "RECOVER")
        self.assertEqual(self.advance(fresh, 0.1).state, "TRACK")

    def test_empty_window_resumes_track_without_search(self):
        self.enter_quiet()
        empty = self.advance(np.zeros((1, 2)), samples=0)
        self.assertEqual(empty.state, "TRACK")
        self.assertFalse(empty.should_plan)
        self.assertIsNone(empty.demand_change)
        self.assertEqual(self.advance(self.shift, 0.1).state, "RECOVER")

    def test_thresholds_scale_with_ep_size(self):
        for gpus in (4, 8):
            scheduler = PaperScheduler(gpus, regular_window=12, recovery_window=6)
            self.assertEqual(scheduler.window_size, 12)
            self.assertFalse(scheduler.evaluate(self.base, 0.049 / gpus, 2).should_plan)
            self.assertEqual(scheduler.evaluate(self.shift, 0.10 / gpus, 2).state, "RECOVER")
            self.assertEqual(scheduler.window_size, 6)


if __name__ == "__main__":
    unittest.main()
