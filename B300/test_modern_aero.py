"""Small layout and correctness-gate fixtures. No server or measured results."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import torch

if __package__:
    from . import modern_aero_hooks as hooks, modern_pilot as pilot, run
else:
    import modern_aero_hooks as hooks, modern_pilot as pilot, run


class ModernAeroTests(unittest.TestCase):
    def test_reject_stale_and_additional_expert_state(self):
        experts = torch.nn.Module()
        for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            dtype = torch.uint8 if name.endswith("weight") else torch.float32
            experts.register_parameter(name, torch.nn.Parameter(torch.zeros(2, 3, dtype=dtype), requires_grad=False))
        mlp = SimpleNamespace(num_fused_shared_experts=0, shared_experts=object(), experts=experts)
        model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)]))
        views = [p.data for p in experts.parameters()]
        hooks.check_weights(model, {0:views}, 0, 1, 2, True)
        with self.assertRaises(ValueError):
            hooks.check_weights(model, {0:views[1:]+[views[0].clone()]}, 0, 1, 2, True)
        experts.register_buffer("extra", torch.ones(2))
        with self.assertRaises(ValueError):
            hooks.check_weights(model, {0:views}, 0, 1, 2, True)

    def test_packed_scale_requires_disjoint_slot_major_layout(self):
        name = "w13_weight_scale_inv"
        packed = torch.empty((32, 16, 4096), dtype=torch.int32).transpose(1, 2)
        self.assertTrue(hooks.supported_layout(name, packed))
        self.assertFalse(hooks.supported_layout("w13_weight", packed))
        self.assertFalse(hooks.supported_layout(name, packed.float()))
        self.assertFalse(hooks.supported_layout(name, packed.transpose(0, 1)))
        self.assertFalse(hooks.supported_layout(name, packed[0:1].expand_as(packed)))
        self.assertFalse(hooks.supported_layout(name, packed[:, ::2]))
        self.assertFalse(hooks.supported_layout(name, packed[:0]))

    def test_neighbor_and_inverse_require_original_bytes(self):
        t = torch.arange(64, dtype=torch.int32).reshape(4, 4, 4).transpose(1, 2)
        snapshot = hooks.snapshot_slots([t], 4, 1, 4, 0)
        self.assertEqual(len(snapshot), 3)
        t[1] += 1
        self.assertEqual(hooks.verify_slots([t], 4, 1, 4, snapshot, False), 2)
        with self.assertRaises(RuntimeError):
            hooks.verify_slots([t], 4, 1, 4, snapshot, True)
        t[1] -= 1
        self.assertEqual(hooks.verify_slots([t], 4, 1, 4, snapshot, True), 3)
        t[0, 0, 0] += 1
        with self.assertRaises(RuntimeError):
            hooks.verify_slots([t], 4, 1, 4, snapshot, False)
        with self.assertRaises(ValueError):
            hooks.snapshot_slots([t], 4, 1, 2, 0)

    def test_physically_remapped_routes(self):
        captured = []
        ctrl = SimpleNamespace(_forward_started=True, _should_record_this_batch=True,
            diagnostic=True, _sample_rows=1, first_moe=0, num_layers=1, topk=2,
            num_physical_experts=4, layers_seen=set(), route_checks=[], total_swaps=0,
            _meta=SimpleNamespace(physical_to_logical_map=torch.tensor([[1,0,2,3]])),
            record_next_layer=lambda ids, layer_id: captured.append(layer_id))
        self.addCleanup(setattr, hooks, "_active", hooks._active)
        hooks._active = ctrl
        info = SimpleNamespace(ep_dispatch_algorithm="static")
        hooks.logical(torch.tensor([[0,2]]))
        hooks.physical(torch.tensor([[1,2],[-1,-1]]), 0, info)
        self.assertTrue(ctrl.route_checks[0].item())
        self.assertEqual(captured, [0])
        with self.assertRaises(RuntimeError):
            hooks.physical(torch.tensor([[1,2]]), 0, info)
        ctrl.layers_seen.clear()
        hooks.physical(torch.tensor([[0,2]]), 0, info)
        self.assertFalse(ctrl.route_checks[-1].item())

    def test_diagnostic_requires_rollback_and_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            diag = folder/"diagnostic"
            for d in (diag, folder/"identity"):
                d.mkdir()
                for stage in ("before", "after"):
                    (d/f"probes_{stage}.jsonl").write_text(
                        '{"index":1,"input_sha256":"a","output_sha256":"b"}\n'*4)
            run.write(diag/"summary.json", dict(valid=True, probes_match=True, completed=2048,
                                               output_len=1, output_tokens=2048))
            log = ("[PB-OEPLB] planner work metric: fixed (mode=padded, alignment=128)\n"
                   "[AERO] TRACK: window=16 recovery=8 budget=1 min_swaps=1\n"
                   "[AERO] window=1 samples=16 state=TRACK change=None headroom=0.1 steps=1 checks=1 swaps=1\n")
            for rank in range(8):
                prefix = f"[TP{rank} EP{rank} PID000] "
                log += prefix+"modern weights verified\n"
                for total in (1,2):
                    log += prefix+"[PB-OEPLB] window#1: issued 1 swap(s)\n"
                    log += prefix+f"[PB-OEPLB] 1 swap(s) done (1.2ms) | total={total} | stage+commit host time\n"
                    log += prefix+f"IPC byte audit passed: rank={rank} tensors={4 if rank < 2 else 0}\n"
                    log += prefix+"published mapping audit passed\n"
                for flag in (False, True):
                    n = (8 if flag else 4) if rank < 2 else 0
                    log += prefix+f"watched slots verified restored={flag} tensors={n}\n"
                log += prefix+"post-commit physical routes verified\n"+prefix+"original placement restored\n"
            (diag/"server.log").write_text(log)
            pilot.validate(folder, "diagnostic")
            for missing in ("watched slots verified", "IPC byte audit passed", "original placement restored", "1 swap(s) done"):
                (diag/"server.log").write_text(log.replace(missing, "", 1))
                with self.assertRaises(RuntimeError):
                    pilot.validate(folder, "diagnostic")
