"""Synthetic unit fixtures only. No benchmark trace or measurements are bundled."""
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .replay_routes import MODELS, replay
else:
    from replay_routes import MODELS, replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.jsonl"

    def trace(self, model="v41flash"):
        spec = MODELS[model]
        meta = dict(ep=8, model_id=model, capture_id="fixture", model_revision="fixture",
                    runtime_revision="fixture", source="native_prefill", unreplicated=True,
                    fixed_placement=True, hash_layers=[0] if model == "v41flash" else [],
                    physical_to_logical="identity", alignment_source="unit test")
        row = [1] * spec.top_k + [0] * (spec.experts - spec.top_k)
        return meta, dict(forward_id=1, tokens=1, block_rows=4, counts=[row] * spec.moe_layers)

    def write(self, *items):
        self.path.write_text("".join(json.dumps(x) + "\n" for x in items))
        return self.path

    def test_align_before_aggregation_and_freeze_hash(self):
        m, f = self.trace()
        r = replay(self.write(m, f, dict(f, forward_id=2)), budget=1)
        self.assertEqual(r["scope"], "offline_planner_only")
        self.assertEqual(r["fit"]["before"]["sum_layer_peaks"], 40 * 6 * 4 * 2)
        self.assertEqual(r["modified_layers"], [1])
        self.assertEqual(r["planned_swaps"], 1)
        self.assertGreater(r["fit"]["peak_sum_reduction_pct"], 0)
        self.assertNotIn("holdout", r)

    def test_holdout_does_not_affect_plan(self):
        m, f = self.trace("glm53")
        later = dict(f, forward_id=3, counts=[row[::-1] for row in f["counts"]])
        r = replay(self.write(m, f, later), budget=1, fit_forwards=1)
        self.assertEqual(r["modified_layers"], [3])
        self.assertEqual(r["holdout"]["peak_sum_reduction_pct"], 0)
        self.assertEqual(r["holdout"]["forwards"], 1)

    def test_v3_fallback_excludes_dense_layers(self):
        m, f = self.trace("v3")
        r = replay(self.write(m, f, dict(f, forward_id=2)), budget=1, fit_forwards=1,
                   token_proxy=True)
        self.assertEqual(r["model_id"], "v3")
        self.assertEqual(r["modified_layers"], [3])
        self.assertEqual(r["fit"]["before"]["sum_layer_peaks"], 58 * 8)

    def test_reject_incomplete_duplicated_or_unverified_data(self):
        m, f = self.trace()
        for records in ((m,), (m, f, f), (m, dict(f, tokens=2)),
                        (m, dict(f, counts=f["counts"][:-1])),
                        (dict(m, unreplicated=False), f), (dict(m, hash_layers=None), f),
                        (dict(m, physical_to_logical=[[0] * 384] * 40), f)):
            with self.assertRaises(ValueError):
                replay(self.write(*records))
        del f["block_rows"]
        with self.assertRaises(ValueError):
            replay(self.write(m, f))
        r = replay(self.path, token_proxy=True)
        self.assertEqual(r["metric"], "token_proxy")
        self.assertEqual(r["fit"]["before"]["sum_layer_peaks"], 40 * 6)
