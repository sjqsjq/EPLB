"""AERO's three-state scheduling policy (§4.5), independent of SGLang."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ScheduleDecision:
    state: str
    should_plan: bool
    demand_change: Optional[float]


class FixedWindowScheduler:
    """Experimental control: search every nonempty window, subject to the
    same per-layer eligibility, planner and migration checks as AERO.
    """

    state = "FIXED"
    sample_interval = 1

    def __init__(self, window_size: int):
        self.window_size = window_size

    def evaluate(self, raw_counts, headroom, sampled_forwards, migration_pending=False):
        search = sampled_forwards > 0 and not migration_pending and bool(raw_counts.any())
        return ScheduleDecision(self.state, search, None)


class PaperScheduler:
    """Advance once per complete evaluation window on globally agreed counts.

    The controller applies the new cadence to subsequent forwards. A search
    permitted by this decision uses the window that just ended.
    """

    def __init__(self, num_gpus: int, regular_window: int = 16, recovery_window: int = 8):
        if num_gpus < 1 or not 0 < recovery_window < regular_window:
            raise ValueError("Expected positive GPU count and 0 < recovery_window < regular_window")
        self.regular_window = regular_window
        self.recovery_window = recovery_window
        self.small_threshold = 0.05 / num_gpus
        self.large_threshold = 0.10 / num_gpus
        self.state = "TRACK"
        self._reference = None
        self._stable_windows = 0
        self._recovery_windows = 0

    @property
    def sample_interval(self) -> int:
        return 4 if self.state == "QUIET" else 1

    @property
    def window_size(self) -> int:
        return self.recovery_window if self.state == "RECOVER" else self.regular_window

    def _compare_and_update(self, counts: np.ndarray) -> Optional[float]:
        # Compare token shares in logical expert order, never physical slots.
        totals = counts.sum(axis=1, keepdims=True)
        active = totals[:, 0] > 0
        shares = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        if self._reference is None:
            self._reference = shares
            return None
        ref = self._reference
        comparable = active & (ref.sum(axis=1) > 0)
        score = None
        if comparable.any():
            current, previous = shares[comparable], ref[comparable]
            dot = (current * previous).sum(axis=1)
            norms = np.linalg.norm(current, axis=1) * np.linalg.norm(previous, axis=1)
            score = float(np.mean(np.clip(1.0 - dot / norms, 0.0, 1.0)))
            ref[comparable] = 0.5 * (current + previous)
        # A newly observed layer starts its own history. Missing layers keep
        # their last reference rather than contributing a zero distance.
        first = active & ~comparable
        ref[first] = shares[first]
        return score

    def evaluate(
        self,
        raw_counts: np.ndarray,
        headroom: float,
        sampled_forwards: int,
        migration_pending: bool = False,
    ) -> ScheduleDecision:
        """Use [layer, logical expert] token counts and normalized padded headroom.

        sampled_forwards counts nonempty Prefill samples after filtering, not
        sampling opportunities or the number of participating workers.
        """
        counts = np.asarray(raw_counts, dtype=np.float64)
        if counts.ndim != 2 or (self._reference is not None and counts.shape != self._reference.shape):
            raise ValueError("Expected a fixed [layer, logical expert] count matrix")
        if sampled_forwards < 0 or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Routing counts and sample count must be nonnegative and finite")
        if not sampled_forwards or not counts.any():
            self.state = "TRACK"
            self._stable_windows = self._recovery_windows = 0
            return ScheduleDecision(self.state, False, None)
        if not np.isfinite(headroom) or headroom < 0:
            raise ValueError("Normalized headroom must be nonnegative and finite")

        change = self._compare_and_update(counts)
        stable = change is not None and change <= 0.01
        shifted = change is not None and change >= 0.05
        small = headroom < self.small_threshold
        large = headroom >= self.large_threshold

        if self.state == "RECOVER":
            if change is None or (shifted and large):
                self._recovery_windows = 0
            else:
                self._recovery_windows += 1
                if self._recovery_windows == 2:
                    self.state = "TRACK"
                    self._recovery_windows = 0
        elif shifted and large:
            self.state = "RECOVER"
            self._stable_windows = 0
        elif self.state == "QUIET":
            if shifted or large:
                self.state = "TRACK"
        else:
            if sampled_forwards >= 2 and stable and small:
                self._stable_windows += 1
            else:
                self._stable_windows = 0
            if self._stable_windows >= 3 and not migration_pending:
                self.state = "QUIET"
                self._stable_windows = 0

        should_plan = self.state != "QUIET" and not small and not migration_pending
        return ScheduleDecision(self.state, should_plan, change)
