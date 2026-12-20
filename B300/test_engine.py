"""No SGLang import, model files, network, or GPUs required."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .engine import audit, build
else:
    from engine import audit, build


class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.server = self.root / "server.log"

    def test_all_methods_use_same_communication_and_kernels(self):
        for ep in (4, 8):
            for method in ("aero", "identity", "eplb"):
                argv, env = build(str(self.root), method, ep, 30999)
                def option(name):
                    return argv[argv.index(name) + 1]
                for key in ("--tp-size", "--dp-size", "--ep-size"):
                    self.assertEqual(option(key), str(ep))
                self.assertIn("--enable-dp-attention", argv)
                self.assertEqual(option("--port"), "30999")
                self.assertEqual(option("--host"), "127.0.0.1")
                self.assertEqual(option("--moe-a2a-backend"), "deepep")
                self.assertEqual(option("--moe-runner-backend"), "deep_gemm")
                self.assertEqual(option("--deepep-mode"), "normal")
                self.assertIn("--disable-cuda-graph", argv)
                self.assertIn("--disable-radix-cache", argv)
                self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
                self.assertEqual("--enable-aero" in argv, method == "aero")
                self.assertEqual("--enable-eplb" in argv, method == "eplb")
                self.assertNotIn("--enable-pb-oeplb", argv)
                self.assertEqual(option("--ep-num-redundant-experts"),
                                 "16" if method == "eplb" else "0")
                if method == "aero":
                    self.assertEqual(option("--pb-oeplb-padding-mode"), "padded")
                if method == "eplb":
                    self.assertEqual(option("--eplb-rebalance-num-iterations"), "100")
                    self.assertEqual(option("--expert-distribution-recorder-buffer-size"), "32")

    def test_static_eplb_requires_explicit_valid_profile(self):
        profile = self.root / "held-out.json"
        with patch.dict(os.environ, B300_STATIC_PROFILE=str(profile)):
            for data in (None, {}, {"logical_count": [[1, 1]]},
                         {"logical_count": [[0] * 128] * 94},
                         {"logical_count": [[1] * 128] * 94, "physical_to_logical_map": []}):
                if data is not None:
                    profile.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    build(str(self.root), "static", 8, 30000)
            profile.write_text(json.dumps({"logical_count": [[2] * 128] * 94}))
            argv, _ = build(str(self.root), "static", 4, 30000)
            self.assertIn(str(profile.resolve()), argv)
            self.assertIn("--init-expert-location", argv)
            self.assertNotIn("--enable-eplb", argv)
            self.assertEqual(argv[argv.index("--ep-num-redundant-experts")+1], "16")

    def test_bad_launch_settings(self):
        for method, ep, port in (("unknown", 4, 30201), ("aero", 2, 30000), ("identity", 8, -1)):
            with self.assertRaises(ValueError):
                build(str(self.root), method, ep, port)
        with patch.dict(os.environ, B300_STAGING_MIB="4096"):
            argv, _ = build(str(self.root), "aero", 8, 30000)
            self.assertEqual(argv[argv.index("--pb-oeplb-migration-staging-mib")+1], "4096")
        (self.root / "config.json").write_text('{"model_type": "deepseek_v3"}')
        with self.assertRaises(ValueError):
            build(str(self.root), "aero", 8, 30000)

    def test_aero_plan_issue_commit_are_distinct_and_rank_deduplicated(self):
        lines = [
            "[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)",
            "[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8",
            "[AERO] window=1 samples=5 state=TRACK change=None headroom=0.04 steps=15 checks=21 swaps=12",
            "[PB-OEPLB] window#1: issued 12 swap(s)",
            "[PB-OEPLB] 12 swap(s) done (4.2ms) | total=12 | stage+commit host time",
            "[AERO] window=2 samples=3 state=QUIET change=0.001 headroom=0.0002 steps=0 checks=0 swaps=0",
            "[AERO] window=3 samples=6 state=RECOVER change=0.062 headroom=0.06 steps=19 checks=23 swaps=17",
            "[PB-OEPLB] skipping plan: staging needs 1073741825 bytes/rank, cap=1073741824",
            "[AERO] window=4 samples=1 state=TRACK change=0.03 headroom=0.015 steps=2 checks=8 swaps=2",
            "[AERO] window=5 samples=1 state=TRACK change=0.03 headroom=0.012 steps=13 checks=8 swaps=12",
            "[PB-OEPLB] window#5: issued 12 swap(s)",
        ]
        self.server.write_text("".join(
            f"[2026-12-18 00:00:00 DP{rank} TP{rank} EP{rank}] {line}\n"
            for line in lines for rank in (1, 0, 2, 3) if not ("[AERO] window=" in line and rank)))
        data = audit(self.server, "aero")
        self.assertTrue(data["active"])
        self.assertEqual(data["alignment"], 128)
        self.assertEqual(data["states"], {"TRACK": 3, "QUIET": 1, "RECOVER": 1})
        self.assertEqual(data["windows"], 5)
        self.assertEqual(data["sampled_forwards"], 16)
        self.assertEqual(data["searches"], 4)
        self.assertEqual(data["candidate_checks"], 60)
        self.assertEqual(data["planned_pairs"], 43)
        self.assertEqual(data["staging_skips"], 1)
        self.assertEqual(data["max_skipped_required_mib"], 1025)
        self.assertEqual(data["issued_pairs"], 24)
        self.assertEqual(data["issued_plans"], 2)
        self.assertEqual(data["commits"], 1)
        self.assertEqual(data["committed_pairs"], 12)
        self.assertEqual(data["host_ms"], 4.2)
        self.assertTrue(any("pending" in warn for warn in data["warnings"]))

    def test_migration_outcome_requires_evidence(self):
        base = ("[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)\n"
                "[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8\n"
                "[AERO] window=1 samples=16 state=TRACK change=None headroom=0.005 "
                "steps=24 checks=24 swaps=7\n")
        def outcome(text):
            self.server.write_text(text)
            return audit(self.server, "aero")["migration_outcome"]
        self.assertEqual(outcome(base), "policy_noop")
        self.assertEqual(outcome(base.replace("swaps=7", "swaps=0")), "policy_noop")
        self.assertEqual(outcome(base.replace("samples=16", "samples=0")), "inactive")
        self.assertEqual(outcome(base.replace("window=1 samples", "window=2 samples")), "unconfirmed")
        self.assertEqual(outcome(base.replace("min_swaps=8", "")), "unconfirmed")
        plan = base.replace("swaps=7", "swaps=8")
        self.assertEqual(outcome(plan), "unconfirmed")
        self.assertEqual(outcome(plan + "skipping plan: staging needs 8192 bytes/rank\n"), "staging_skipped")
        issued = plan + "[PB-OEPLB] window#1: issued 8 swap(s)\n"
        self.assertEqual(outcome(issued), "unconfirmed")
        self.assertEqual(outcome(issued + "[PB-OEPLB] 8 swap(s) done (1.0ms) | total=8 | "
                                 "stage+commit host time\n"), "committed")

    def test_fixed_and_empty_windows(self):
        text = ("[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)\n"
                "[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8\n"
                "[AERO] window=1 samples=0 state=FIXED change=None headroom=0 steps=0 checks=0 swaps=0\n")
        self.server.write_text(text)
        self.assertFalse(audit(self.server, "aero")["active"])
        self.server.write_text(text.replace("samples=0", "samples=3"))
        result = audit(self.server, "aero")
        self.assertTrue(result["active"])
        self.assertEqual(result["states"], {"FIXED": 1})
        self.assertEqual(result["commits"], 0)

    def test_methods_cannot_be_relabelled(self):
        self.server.write_text(
            "server_args=ServerArgs(enable_eplb=False, enable_pb_oeplb=False, "
            "ep_num_redundant_experts=0, init_expert_location='trivial')\n"
            "The server is fired up and ready to roll!\n")
        self.assertTrue(audit(self.server, "identity")["active"])
        self.assertFalse(audit(self.server, "aero")["active"])
        self.assertFalse(audit(self.server, "static")["active"])
        self.server.write_text("init_expert_location from init_by_eplb using ServerArgs.init_expert_location\n")
        self.assertTrue(audit(self.server, "static")["active"])
        self.assertFalse(audit(self.server, "eplb")["active"])
        self.server.write_text(
            "[EPLBManager] system started, will rebalance per 100 iterations.\n"
            "[DP0 TP0 EP0] [EPLBManager] rebalance end time=1.234s\n"
            "[DP1 TP1 EP1] [EPLBManager] rebalance end time=1.237s\n")
        result = audit(self.server, "eplb")
        self.assertTrue(result["active"])
        self.assertEqual(result["eplb_updates"], 1)
        self.assertFalse(audit(self.server, "identity")["active"])


if __name__ == "__main__":
    unittest.main()
