import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import modern_pairs as pairs
else:
    import modern_pairs as pairs


class PairTests(unittest.TestCase):
    def test_order_balances_each_scenario(self):
        for scenario in pairs.SCENARIOS:
            orders = [pairs.order(block, scenario) for block in (1, 2, 3)]
            for position in zip(*orders):
                self.assertCountEqual(position, pairs.ARMS)

    def test_rank_divergence_fails_even_if_totals_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = (
                "The server is fired up and ready to roll!\n"
                "[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)\n"
                "[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8\n"
                "[AERO] window=1 samples=16 state=TRACK change=None headroom=0.1 steps=8 checks=8 swaps=8\n"
            )
            for rank in range(8):
                prefix = f"[TP{rank} EP{rank} PID123] "
                log += prefix + "[AERO] modern weights verified\n"
                log += prefix + "[PB-OEPLB] window#1: issued 8 swap(s)\n"
                log += prefix + "[PB-OEPLB] 8 swap(s) done (1.2ms) | total=8 | stage+commit host time\n"
            path = folder / "server.log"
            path.write_text(log)
            self.assertEqual(pairs.verify_server(folder, "aero")["commits"], 1)
            with self.assertRaises(RuntimeError):
                pairs.verify_server(folder, "identity")
            path.write_text(
                log.replace("EP3 PID123] [PB-OEPLB] window#1", "EP3 PID123] [PB-OEPLB] window#2")
            )
            with self.assertRaises(RuntimeError):
                pairs.verify_server(folder, "aero")

    def test_serial_changes_and_cached_tokens_block_export(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pairs, "COUNT", 4):
            path = Path(tmp)
            rows = [
                dict(
                    index=i,
                    input_sha256=str(i),
                    output_sha256=str(i),
                    input_tokens=1024,
                    output_tokens=1,
                    ttft_ms=2,
                )
                for i in range(4)
            ]

            def write(name):
                (path / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))

            cfg = dict(count=4, workload_sha256="a", concurrency=128, probes=4)
            pairs.run.write(
                path / "summary.json",
                dict(
                    cfg,
                    valid=True,
                    probes_match=True,
                    errors=0,
                    completed=4,
                    output_tokens=4,
                    input_len=1024,
                    output_len=1,
                    requests_per_s=4,
                    duration_s=1,
                    p95_ttft_ms=2,
                    outputs_sha256=pairs.client.digest([r["output_sha256"] for r in rows]),
                ),
            )
            for name in ("requests", "probes_before", "probes_after"):
                write(name)
            pairs.read_trial(path, cfg)
            rows[0]["cached_tokens"] = 2
            write("requests")
            with self.assertRaises(ValueError):
                pairs.read_trial(path, cfg)
            rows[0]["cached_tokens"] = 0
            write("requests")
            rows[0]["output_sha256"] = "z"
            write("probes_after")
            with self.assertRaises(ValueError):
                pairs.read_trial(path, cfg)
