"""Synthetic controls for private, non-timed placement verification."""
import tempfile
from pathlib import Path
import unittest

if __package__:
    from . import modern_layout as layout, run
else:
    import modern_layout as layout, run


class LayoutTests(unittest.TestCase):
    def test_every_rank_has_same_layout_and_exact_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for r in range(8):
                (folder/f"online.{r}.json").write_text("{}")
                (folder/f"online.{r}.count").write_text("1"*64)
            expected = layout.check_layout(folder, "online")
            (folder/"online.6.count").write_text("1"*63)
            with self.assertRaises(ValueError):
                layout.check_layout(folder, "online")
            (folder/"online.6.count").write_text("1"*64)
            (folder/"online.6.json").write_text("[]")
            with self.assertRaises(ValueError):
                layout.check_layout(folder, "online", expected)

    def test_per_domain_counts_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("original", "repeat", "online", "direct"):
                rows = list(range(64))
                if name in ("online", "direct"):
                    rows[32] = 4
                run.write(folder/f"{name}-probes.json", rows)
            r = layout.compare(folder)
            self.assertEqual(r["original_online"], [0,0,1,0])
            self.assertEqual(r["online_direct"], [0,0,0,0])
            self.assertEqual(r["original_repeat"], [0,0,0,0])

    def test_need_all_rank_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = ("[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)\n"
                   "[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8\n"
                   "[AERO] window=1 samples=16 state=TRACK change=None headroom=0.1 steps=8 checks=8 swaps=8\n")
            for rank in range(8):
                prefix = f"[TP{rank} EP{rank} PID123] "
                log += prefix+"[PB-OEPLB] window#1: issued 8 swap(s)\n"
                log += prefix+"[PB-OEPLB] 8 swap(s) done (1.2ms) | total=8 | stage+commit host time\n"
                log += prefix+f"IPC byte audit passed: rank={rank} tensors=8\n"
                log += prefix+"published mapping audit passed\n"
            (folder/"online.log").write_text(log)
            self.assertEqual(layout.verify_moves(folder)["verified_tensors"], 64)
            (folder/"online.log").write_text(log.replace("rank=3", "rank=7"))
            with self.assertRaises(RuntimeError):
                layout.verify_moves(folder)
