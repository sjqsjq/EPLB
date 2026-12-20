"""Probe only. Check actual DeepEP send IDs against the router before remapping."""

import json
import torch


class DispatchAudit:
    def __init__(self, folder):
        self.folder = folder
        self.total = None
        self.last = None
        self.active = False

    def write(self, **values):
        with self.path.open("a") as f:
            print(json.dumps(dict(total=self.total, **values)), file=f)

    def observe(self, c):
        if c is None or c.total_swaps == self.total:
            return
        self.path = self.folder / f"dispatch-{c.async_executor.my_rank}.jsonl"
        live = c._meta.physical_to_logical_map_cpu
        self.total = c.total_swaps
        if self.last is None:
            if self.total:
                raise RuntimeError("Missing initial layout")
            self.last = live.clone()
        delta = live != self.last
        self.last = live.clone()
        self.changed = delta.to(c._meta.physical_to_logical_map.device)
        self.write(kind="layout", changed=int(delta.sum().item()))

    def begin(self, c):
        self.observe(c)
        self.active = c is not None and c._should_record_this_batch
        self.selected = self.translated = None
        self.checks = {}

    def logical(self, c, ids):
        if self.active:
            if self.selected is not None:
                raise RuntimeError("Missing dispatch before next router")
            self.selected = ids[: c._sample_rows].clone()

    def physical(self, c, ids, layer):
        if self.active:
            if self.selected is None or self.translated is not None or layer in self.checks:
                raise RuntimeError("Unmatched physical route")
            self.layer = layer
            self.translated = ids[: c._sample_rows].clone()

    def send(self, c, ids):
        if not self.active:
            return
        if self.translated is None:
            raise RuntimeError("DeepEP dispatch without a routed layer")
        x = ids[: c._sample_rows].long()
        layer = self.layer
        if x.shape != self.selected.shape or x.shape != self.translated.shape:
            raise RuntimeError(f"Dispatch shape changed at layer {layer}")
        valid = (x >= 0) & (x < c.num_physical_experts)
        safe = x.clamp(0, c.num_physical_experts - 1)
        recovered = c._meta.physical_to_logical_map[layer, safe]
        wrong = ~valid | (self.selected != recovered) | (self.translated != x)
        touched = self.changed[layer, safe] & valid
        self.checks[layer] = torch.stack((wrong.sum(), touched.sum()))
        self.selected = self.translated = None

    def finish(self, c):
        if not self.active:
            return
        self.active = False
        layers = list(range(c.first_moe, c.num_layers))
        if sorted(self.checks) != layers or self.selected is not None:
            raise RuntimeError("Missing real DeepEP dispatch in sampled forward")
        counts = torch.stack([self.checks[k] for k in layers]).cpu().tolist()
        first = next((k for k, (wrong, _) in zip(layers, counts) if wrong), None)
        self.write(
            kind="sample",
            forward=c._forward_id,
            rows=int(c._sample_rows),
            checks=int(c._sample_rows) * c.topk * len(layers),
            moved_hits=sum(n for _, n in counts),
            mismatches=sum(n for n, _ in counts),
            first_layer=first,
        )
        if first is not None:
            raise RuntimeError(f"Dispatched ID mismatch at layer {first}")
