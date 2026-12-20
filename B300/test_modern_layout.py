"""Synthetic controls for private, non-timed placement verification."""

import json
import tempfile
import torch
from types import SimpleNamespace
from pathlib import Path
import unittest

if __package__:
    from . import modern_layout as layout, modern_dispatch_audit as audit, run
else:
    import modern_layout as layout, modern_dispatch_audit as audit, run


class LayoutTests(unittest.TestCase):
    def test_every_rank_has_same_layout_and_exact_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for r in range(8):
                (folder / f"online.{r}.json").write_text("{}")
                (folder / f"online.{r}.count").write_text("1" * 64)
            expected = layout.check_layout(folder, "online")
            (folder / "online.6.count").write_text("1" * 63)
            with self.assertRaises(ValueError):
                layout.check_layout(folder, "online")
            (folder / "online.6.count").write_text("1" * 64)
            (folder / "online.6.json").write_text("[]")
            with self.assertRaises(ValueError):
                layout.check_layout(folder, "online", expected)

    def test_per_domain_counts_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("original", "repeat", "online", "direct"):
                rows = list(range(64))
                if name in ("online", "direct"):
                    rows[32] = 4
                run.write(folder / f"{name}-probes.json", rows)
            r = layout.compare(folder)
            self.assertEqual(r["original_online"], [0, 0, 1, 0])
            self.assertEqual(r["online_direct"], [0, 0, 0, 0])
            self.assertEqual(r["original_repeat"], [0, 0, 0, 0])

    def test_need_all_rank_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = (
                "[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)\n"
                "[AERO] TRACK: window=16 recovery=8 budget=300 min_swaps=8\n"
                "[AERO] window=1 samples=16 state=TRACK change=None headroom=0.1 steps=8 checks=8 swaps=8\n"
            )
            for rank in range(8):
                prefix = f"[TP{rank} EP{rank} PID123] "
                log += prefix + "[PB-OEPLB] window#1: issued 8 swap(s)\n"
                log += prefix + "[PB-OEPLB] 8 swap(s) done (1.2ms) | total=8 | stage+commit host time\n"
                log += prefix + f"IPC byte audit passed: rank={rank} tensors=8\n"
                log += prefix + "published mapping audit passed\n"
            (folder / "online.log").write_text(log)
            for r in range(8):
                events = [
                    dict(total=0, kind="layout", changed=0),
                    dict(
                        total=0,
                        kind="sample",
                        forward=1,
                        rows=1,
                        checks=8,
                        moved_hits=0,
                        mismatches=0,
                        first_layer=None,
                    ),
                    dict(total=8, kind="layout", changed=16),
                ]
                (folder / f"dispatch-{r}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events))
            result = layout.verify_moves(folder)
            self.assertEqual(result["verified_tensors"], 64)
            self.assertEqual(result["dispatch"]["uncovered_commits"], [1])
            (folder / "online.log").write_text(log.replace("rank=3", "rank=7"))
            with self.assertRaises(RuntimeError):
                layout.verify_moves(folder)

    def test_real_send_is_checked_against_unmodified_router(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            pt = torch.tensor([[0, 1, 2, 3]])
            c = SimpleNamespace(
                total_swaps=0,
                async_executor=SimpleNamespace(my_rank=0),
                _meta=SimpleNamespace(physical_to_logical_map_cpu=pt, physical_to_logical_map=pt),
                first_moe=0,
                num_layers=1,
                num_physical_experts=4,
                topk=2,
                _sample_rows=1,
                _forward_id=9,
                _should_record_this_batch=True,
            )
            observer = audit.DispatchAudit(d)
            observer.observe(c)
            pt[0] = torch.tensor([2, 1, 0, 3])
            c.total_swaps = 1
            observer.begin(c)
            selection = torch.tensor([[0, 3], [-1, -1]])
            observer.logical(c, selection)
            selection[0, 0] = 2
            observer.physical(c, selection, 0)
            observer.send(c, selection)
            observer.finish(c)
            f = d / "dispatch-0.jsonl"
            result = json.loads(f.read_text().splitlines()[-1])
            self.assertEqual(result["moved_hits"], 1)
            self.assertEqual(result["checks"], 2)
            observer.begin(c)
            observer.logical(c, torch.tensor([[0, 3]]))
            observer.physical(c, selection, 0)
            observer.send(c, torch.tensor([[0, 3]]))
            with self.assertRaisesRegex(RuntimeError, "layer 0"):
                observer.finish(c)
            self.assertEqual(json.loads(f.read_text().splitlines()[-1])["first_layer"], 0)
