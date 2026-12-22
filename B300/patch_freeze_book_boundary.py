"""Diagnostic-only fixed Prover layout and common Book boundary state."""
import argparse
from pathlib import Path
import shutil

from patch_first_wave_trace import replace_once

BOUNDARY = '''    def _diagnostic_book_boundary(self, forward_batch):
        if self._diag_mode is None or self._diag_book_started:
            return
        global_prefill = forward_batch.is_extend_in_batch if self.dp_size > 1 else forward_batch.forward_mode.is_extend()
        if not global_prefill or not os.path.isfile(self._diag_boundary_file):
            return
        initial = (self.async_executor.busy, self.total_swaps, self._forward_started,
                   self.async_executor.pending is not None, self.async_executor.ipc.cached is not None,
                   self._qwen_checked)
        initial_all = self.async_executor.ipc.gather(initial)
        if len(initial_all) != self.ep_size or any(item != (False, 0, False, False, False, True) for item in initial_all):
            raise RuntimeError("Unexpected migration, live forward, IPC cache or weight audit state at boundary")
        # Client publishes the shared marker only after its entire Prover
        # segment is drained and before it submits any Book request.
        self._flush_padded_work()
        samples, _ = self._padding_work.take_window_metadata()
        self._diagnostic_route_counts(self.load, samples, "prover_tail")
        self._clear_loads()
        self._aero = PaperScheduler(self.ep_size, self.cfg.regular_window, self.cfg.recovery_window)
        self._steps_since_last_check = 0
        self._sample_interval = self._aero.sample_interval
        self._forward_id = 0
        self._pending_begin_s = 0.0
        self._cum_swap_s = 0.0
        self._budget_warned = False
        self._prefill_batch_counter = 0
        self.total_tokens = 0
        self._serving_t0 = time.perf_counter()
        placement = self._fetch_metadata().physical_to_logical_map.cpu().numpy()
        digest = hashlib.sha256(placement.tobytes()).hexdigest()
        local = (digest, self._aero.state, self._aero._reference is None,
                 self._aero._stable_windows, self._aero._recovery_windows,
                 self._forward_id, self._steps_since_last_check, self._sample_interval,
                 self._padding_work._count, len(self._padding_work._valid),
                 len(self._padding_work._observations), self._unflushed_samples,
                 self.async_executor.busy, self.total_swaps,
                 int((self.load.count_nonzero() + self._padded_load.count_nonzero()).item()))
        expected = (self._diag_layout_sha, 'TRACK', True, 0, 0, 0, 0, 1, 0, 0, 0, False, False, 0, 0)
        agreed = self.async_executor.ipc.gather(local)
        if len(agreed) != self.ep_size or any(record != expected for record in agreed):
            raise RuntimeError("Diagnostic boundary layout, sampling or scheduler initial state differs")
        started = time.perf_counter()
        error = None
        weight_hash = hashlib.sha256()
        try:
            torch.cuda.synchronize()
            from .async_swapper import _tensor_digest
            weights = self.async_executor._get_routed_weights()
            _validate_fp8_weight_views(self.model_runner.model, weights, range(self.num_layers), self.num_local)
            for layer, tensors in sorted(weights.items()):
                for index, tensor in enumerate(tensors):
                    weight_hash.update(repr((layer, index, tuple(tensor.shape), str(tensor.dtype))).encode())
                    weight_hash.update(_tensor_digest(tensor))
        except Exception as exc:
            error = type(exc).__name__
        audit = self.async_executor.ipc.gather((self._rank, weight_hash.hexdigest(), error))
        if [item[0] for item in audit] != list(range(self.ep_size)) or any(item[2] for item in audit):
            raise RuntimeError("Incomplete all-rank routed weight digests")
        evidence = [item[:2] for item in audit]
        # Freeze establishes the reference; adapt checks every rank before Book.
        path = self._diag_weight_file
        error = None
        try:
            if self._diag_mode == "freeze":
                if self._rank == 0:
                    if os.path.exists(path):
                        raise RuntimeError("Preserve existing weight reference")
                    tmp = path + ".tmp"
                    with open(tmp, "x") as out:
                        json.dump(evidence, out)
                    os.replace(tmp, path)
            else:
                with open(path) as source:
                    reference = json.load(source)
                if reference != [list(item) for item in evidence]:
                    raise RuntimeError("Actual Book starting routed weights differ")
        except Exception as exc:
            error = type(exc).__name__
        # All workers finish the gate before any of them executes Book.
        ready = self.async_executor.ipc.gather(error)
        if len(ready) != self.ep_size or any(ready):
            raise RuntimeError("Book boundary weight agreement gate failed")
        self._diag_book_started = True
        logger.info("[AERO-DIAG-BOOK-BOUNDARY] layout_sha256=%s state=TRACK forward=0 sample_interval=1 pending=0 counts_zero=1 reference_empty=1 mode=%s weight_sha256=%s hash_gate_ms=%.3f",
                    digest, self._diag_mode, weight_hash.hexdigest(), 1000*(time.perf_counter()-started))

    def _diagnostic_route_counts(self, raw, samples, phase=None):
        if self._diag_mode is None or self._rank != 0 or not samples:
            return
        if phase is None:
            phase = "book" if self._diag_book_started else "prover"
        logical = raw.new_empty(raw.shape, device="cpu")
        logical.scatter_(1, self._meta.physical_to_logical_map_cpu.long(), raw.cpu())
        with open(self._diag_routes_file, "a") as out:
            print(json.dumps(dict(phase=phase, window=self.window_count, samples=samples,
                                  logical_count=logical.tolist())), file=out)

'''

INIT = '''        self._diag_mode = os.getenv("AERO_DIAG_BOOK_MODE")
        self._diag_book_started = False
        if self._diag_mode is not None:
            if self._diag_mode not in ("freeze", "adapt") or not cfg.enable_aero:
                raise ValueError("Invalid diagnostic Book boundary mode")
            self._diag_boundary_file = os.environ["AERO_DIAG_BOUNDARY_FILE"]
            self._diag_layout_sha = os.environ["AERO_DIAG_LAYOUT_SHA256"]
            self._diag_weight_file = os.environ["AERO_DIAG_WEIGHT_FILE"]
            self._diag_routes_file = os.environ["AERO_DIAG_ROUTES_FILE"]
'''

CLIENT = '''        if phase == 0 and scenario == "prover_book":
            marker = os.getenv("AERO_DIAG_BOUNDARY_FILE")
            if marker:
                Path(marker).touch(exist_ok=False)
'''


def patch(code,package):
    controller=code/'OEPLB/src/controller.py';text=replace_once(controller.read_text(),'import logging\n','import logging\nimport os\nimport json\n')
    text=replace_once(text,'        self.cfg = cfg\n','        self.cfg = cfg\n'+INIT)
    anchor='    def on_forward_pass_start(self, forward_batch):'
    text=replace_once(text,anchor,BOUNDARY+anchor)
    text=replace_once(text,'        self._forward_started = True\n','        self._diagnostic_book_boundary(forward_batch)\n        self._forward_started = True\n')
    text=replace_once(text,'        stats = compute_headroom(work, self.ep_size, blocks)','        self._diagnostic_route_counts(raw, samples)\n        stats = compute_headroom(work, self.ep_size, blocks)')
    text=replace_once(text,'        if decision.should_plan and stats.eligible.any():','        if (decision.should_plan and stats.eligible.any() and\n                (self._diag_mode is None or self._diag_book_started)):')
    text=replace_once(text,'        if plan and len(plan.swaps) >= self.cfg.min_swap_ops:', '        if (plan and len(plan.swaps) >= self.cfg.min_swap_ops and\n                (self._diag_mode is None or (self._diag_book_started and self._diag_mode == "adapt"))):')
    client=code/'B300/client.py';c=replace_once(client.read_text(),'import math\n','import math\nimport os\n')
    c=replace_once(c,'        if failed:\n            break\n    return sorted(rows', '        if failed:\n            break\n'+CLIENT+'    return sorted(rows')
    for path,value in ((controller,text),(client,c)):
        compile(value,str(path),'exec');path.write_text(value)
    shutil.copyfile(controller,package/'srt/managers/pb_oeplb/controller.py')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('code',type=Path);p.add_argument('package',type=Path);a=p.parse_args();patch(a.code,a.package)
