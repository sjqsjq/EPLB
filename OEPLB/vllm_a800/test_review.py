"""Offline checks of the eight-rank event contract, paired reports and run matrix."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import review, run
else:
    import review
    import run


READY = {"event": "ready", "initial_map": "A"}
WARM = {"event": "warmup_complete"}
STAGE = dict(event="window", step=16, active_map="A", target_map="B",
             action="staged", planned=9, sampled=4, state="TRACK",
             searched=True, checks=17, block_sizes=[64, 128])
COMMIT = dict(event="commit", step=17, planned_at=16, active_map="B", swaps=9)


class Events(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def record(self, *events, ranks=range(8)):
        for rank in ranks:
            rows = [json.dumps(dict(e, rank=rank, wall_ns=rank * 7, cpu_decision_ms=rank / 10))
                    for e in events]
            (self.folder / f"rank{rank}.jsonl").write_text("\n".join(rows) + "\n")

    def test_distinct_timings_do_not_multiply_work(self):
        skipped = dict(STAGE, step=32, active_map="B", action="staging_skipped",
                       planned=10, block_sizes=[32, 64], state="RECOVER")
        self.record(READY, WARM, STAGE, COMMIT, skipped)
        totals = review.verify_events(self.folder, "aero")
        self.assertEqual(totals["windows"], 2)
        self.assertEqual(totals["planned"], 19)
        self.assertEqual(totals["commits"], 1)
        self.assertEqual(totals["committed_swaps"], 9)
        self.assertEqual(totals["checks"], 34)
        self.assertEqual(totals["staging_skips"], 1)
        self.assertEqual(totals["states"], {"TRACK": 1, "RECOVER": 1})
        self.assertEqual(totals["block_sizes"], [32, 64, 128])
        self.assertFalse(totals["pending_at_end"])

    def test_uncommitted_plans_are_not_commits(self):
        for action in ("staged", "below_min_swaps", "staging_skipped"):
            with self.subTest(action=action):
                self.record(READY, WARM, dict(STAGE, action=action))
                totals = review.verify_events(self.folder, "aero")
                self.assertEqual(totals["committed_swaps"], 0)
                self.assertEqual(totals["commits"], 0)
                self.assertEqual(totals["pending_at_end"], action == "staged")

    def test_disagreement_and_missing_or_mislabeled_rank(self):
        self.record(READY, WARM, STAGE, COMMIT)
        self.record(READY, WARM, STAGE, dict(COMMIT, active_map="C"), ranks=[7])
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            review.verify_events(self.folder, "aero")
        last = self.folder / "rank7.jsonl"
        last.write_bytes((self.folder / "rank0.jsonl").read_bytes())
        with self.assertRaisesRegex(ValueError, "wrong rank"):
            review.verify_events(self.folder, "aero")
        last.unlink()
        with self.assertRaises(FileNotFoundError):
            review.verify_events(self.folder, "aero")

    def test_reject_invalid_history_even_when_ranks_agree(self):
        for events in ((READY, STAGE), (READY, WARM, WARM, STAGE),
                       (READY, WARM, dict(STAGE, sampled=0)), (READY, WARM, COMMIT),
                       (READY, WARM, STAGE, dict(COMMIT, planned_at=12)),
                       (READY, WARM, STAGE, dict(COMMIT, step=18)),
                       (READY, WARM, STAGE, dict(COMMIT, swaps=7)),
                       (READY, WARM, STAGE, dict(COMMIT, active_map="C")),
                       (READY, WARM, STAGE, COMMIT, STAGE),
                       (READY, WARM, STAGE, dict(STAGE, step=32))):
            with self.subTest(events=events), self.assertRaises(RuntimeError):
                self.record(*events)
                review.verify_events(self.folder, "aero")

    def test_native_eplb_boundaries(self):
        self.assertEqual(review.verify_events(self.folder, "identity"), {})
        self.record(WARM)
        with self.assertRaises(RuntimeError):
            review.verify_events(self.folder, "eplb")
        self.record(WARM, *(dict(event="native_boundary", active_map=m) for m in "AAB"))
        totals = review.verify_events(self.folder, "eplb")
        self.assertEqual(totals["native_boundaries"], 3)
        self.assertEqual(totals["native_maps_seen"], 2)


def trial_set():
    return {name: dict(config=dict(model="aero", workload="single", requests=512, concurrency=64,
                                   input_len=256, output_len=8, segment_size=None,
                                   seed=42, out=name, tokenizer="local", data=["prover"]),
                       requests=512, completed=512, valid=True, workload_sha256="same-inputs",
                       probe_before="greedy-test", probe_after="greedy-test",
                       outputs_sha256="same-outputs", events=dict(commits=0), requests_per_s=rate)
            for name, rate in [("identity", 100), ("aero", 120), ("eplb", 150)]}


class Comparisons(unittest.TestCase):
    def test_keep_regressions_zero_commits_and_stream_differences(self):
        trials = trial_set()
        trials["identity"]["outputs_sha256"] = "different"
        report = review.compare(trials)
        self.assertFalse(report["committed_during_measurement"])
        self.assertAlmostEqual(report["throughput_gain_pct"]["identity"], 20)
        self.assertAlmostEqual(report["throughput_gain_pct"]["eplb"], -20)
        self.assertEqual(report["stream_output_matches"], dict(identity=False, eplb=True))

    def test_reject_unmatched_streams_and_serial_probes(self):
        for field, value in (("workload_sha256", "changed"), ("valid", False),
                             ("probe_before", "different"), ("probe_after", "different")):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                trials = trial_set()
                trials["eplb"][field] = value
                review.compare(trials)

    def test_matching_prompt_hash_is_not_enough(self):
        changed = dict(model="other", workload="switch", requests=256,
                       concurrency=128, input_len=512, output_len=32,
                       segment_size=128, seed=43)
        for key, value in changed.items():
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "configurations"):
                trials = trial_set()
                trials["aero"]["config"][key] = value
                review.compare(trials)

    def test_group_paired_percentages_by_workload(self):
        trials = trial_set()
        first = dict(review.compare(trials), workload="single")
        trials["aero"].update(requests_per_s=160, events=dict(commits=3), outputs_sha256="x")
        trials["identity"]["requests_per_s"] = 200
        second = dict(review.compare(trials), workload="single")
        summary = review.summarize([first, second, dict(first, workload="switch")])
        self.assertEqual(summary["single"]["blocks"], 2)
        self.assertEqual(summary["single"]["blocks_with_commit"], 1)
        self.assertEqual(summary["single"]["blocks_with_output_difference"], 1)
        self.assertAlmostEqual(summary["single"]["mean_paired_gain_pct"]["identity"], 0)
        self.assertAlmostEqual(summary["switch"]["mean_paired_gain_pct"]["identity"], 20)


class Matrix(unittest.TestCase):
    def test_rotated_starts_cover_both_workloads(self):
        cases = list(run.matrix("prefill", "both", 3))
        self.assertEqual(len(cases), 6)
        for workload in ("single", "switch"):
            order = [row["order"] for row in cases if row["workload"] == workload]
            self.assertEqual([m[0] for m in order], ["identity", "eplb", "aero"])
            for methods in order:
                self.assertCountEqual(methods, ["identity", "eplb", "aero"])
        smoke = list(run.matrix("smoke", "both", 1))
        self.assertEqual(smoke, [dict(workload="single", block=1, order=["identity", "aero"])])

    def test_backend_and_redundancy(self):
        args = SimpleNamespace(model=Path("/model"), port=18765, communicator="pynccl")
        baseline = run.launch_args(args, "identity")
        self.assertNotIn("--enable-eplb", baseline)
        self.assertNotIn("--worker-cls", baseline)
        self.assertIn("--enable-expert-parallel", baseline)
        for option, value in (("--tensor-parallel-size", "8"), ("--dtype", "bfloat16"),
                              ("--moe-backend", "triton"), ("--host", "127.0.0.1")):
            self.assertEqual(baseline[baseline.index(option) + 1], value)
        for method, replicas in (("aero", 0), ("eplb", 16)):
            cmd = run.launch_args(args, method)
            self.assertEqual(cmd[:len(baseline)], baseline)
            self.assertIn("--enable-eplb", cmd)
            cfg = json.loads(cmd[cmd.index("--eplb-config") + 1])
            self.assertEqual(cfg["num_redundant_experts"], replicas)
            self.assertEqual(cfg["communicator"], "pynccl")
        with self.assertRaises(ValueError):
            run.launch_args(args, "unknown")

    def test_plan_is_offline_and_probe_is_serial(self):
        buf = StringIO()
        with redirect_stdout(buf), patch.object(run, "run_task", side_effect=AssertionError):
            run.main(["plan", "--model", "/model", "--blocks", "2"])
        obj = json.loads(buf.getvalue())
        self.assertEqual(len(obj["cases"]), 4)
        self.assertEqual(obj["profile"]["output_len"], 1)
        args = SimpleNamespace(stage="mixed", model="/model", port=18765)
        for probe in (False, True):
            cmd = run.client_args(args, Path("tmp"), "switch", probe)
            self.assertEqual(cmd.count("--data"), 1 if probe else 2)
            self.assertEqual(cmd[cmd.index("--output-len")+1], "2" if probe else "32")
            if probe:
                self.assertEqual(cmd[cmd.index("--concurrency")+1], "1")


if __name__ == "__main__":
    unittest.main()
