"""Use exact normal DeepEP sender layout counts after the existing dispatch event wait."""
from pathlib import Path

import run


def replace(path, old, new):
    code=path.read_text()
    if path.is_symlink() or code.count(old)!=1:
        raise ValueError(f'Unexpected isolated source anchor in {path.name}')
    code=code.replace(old,new);compile(code,str(path),'exec');path.write_text(code)


def patch(runtime):
    srt=runtime/'sglang/srt'
    modern=srt/'managers/pb_oeplb/modern.py'
    controller=srt/'managers/pb_oeplb/controller.py'
    dispatcher=srt/'layers/moe/token_dispatcher/deepep.py'
    replace(modern,'_active = None\n','_active = None\n_layout_reuse = os.getenv("AERO_DEEPEP_LAYOUT_COUNT") == "1"\n')
    replace(modern,'        _active = init(runner)\n', '''        _active = init(runner)
        if _layout_reuse:
            logger.info("[AERO-LOCAL073-LAYOUT] enabled=1")
            _active._pending_layout = None
            _active._layout_reused = 0
            _active._layout_fallback = 0
''')
    replace(modern,'    c.record_next_layer(ids, layer_id=layer)\n', '''    if _layout_reuse and c._padding_work is not None and ids.shape[0] == c._sample_rows:
        if c._pending_layout is not None:
            raise RuntimeError("Previous sampled physical layer was not consumed by DeepEP dispatch")
        c._pending_layout = (layer, ids)
    else:
        c.record_next_layer(ids, layer_id=layer)
        if _layout_reuse:
            c._layout_fallback += 1


def layout_pending():
    return _layout_reuse and _active is not None and _active._pending_layout is not None


def consume_layout(payload):
    c = _active
    layer, ids = c._pending_layout
    c._pending_layout = None
    counts, rows = payload if payload is not None else (None, -1)
    if (counts is not None and rows == ids.shape[0] and counts.shape == (c.num_physical_experts,)
            and counts.dtype in (torch.int32, torch.int64) and counts.device == ids.device and counts.is_cuda):
        # dispatch_b has already installed the normal DeepEP completion event on this stream.
        counts.record_stream(torch.cuda.current_stream(counts.device))
        c.record_next_layer(ids, layer_id=layer, layout_counts=counts)
        c._layout_reused += 1
    else:
        c.record_next_layer(ids, layer_id=layer)
        c._layout_fallback += 1
''')
    replace(modern,'    if c._should_record_this_batch:\n        if len(c.layers_seen)', '''    if _layout_reuse and c._pending_layout is not None:
        raise RuntimeError("Sampled DeepEP layout count was not consumed")
    if c._should_record_this_batch:
        if len(c.layers_seen)''')
    replace(controller,'    def record_next_layer(self, topk_ids: torch.Tensor, layer_id=None):',
            '    def record_next_layer(self, topk_ids: torch.Tensor, layer_id=None, layout_counts=None):')
    replace(controller,'''        flat = topk_ids.reshape(-1)
        mask = (flat >= 0) & (flat < self.num_physical_experts)
        target = self.load if self._padding_work is None else self._padding_work.current
        target[layer_id].scatter_add_(
            dim=0, index=flat.masked_fill(~mask, 0).long(), src=mask.long()
        )''','''        target = self.load if self._padding_work is None else self._padding_work.current
        if layout_counts is not None:
            target[layer_id].add_(layout_counts)
        else:
            flat = topk_ids.reshape(-1)
            mask = (flat >= 0) & (flat < self.num_physical_experts)
            target[layer_id].scatter_add_(
                dim=0, index=flat.masked_fill(~mask, 0).long(), src=mask.long()
            )''')
    replace(controller,'        self.window_count += 1\n        raw, padded = self._load_snapshot()', '''        self.window_count += 1
        if hasattr(self, '_layout_reused'):
            logger.info("[AERO-LOCAL073-LAYOUT] window=%d reused=%d fallback=%d", self.window_count,
                        self._layout_reused, self._layout_fallback)
        raw, padded = self._load_snapshot()''')
    replace(dispatcher,'        get_global_expert_distribution_recorder().on_deepep_dispatch_normal(\n', '''        if _aero.layout_pending():
            self._aero_layout_payload = (num_tokens_per_expert, int(topk_ids.shape[0]))
        get_global_expert_distribution_recorder().on_deepep_dispatch_normal(
''')
    replace(dispatcher,'''        event.current_stream_wait() if self.async_finish else ()

        if isinstance(hidden_states, tuple):''','''        event.current_stream_wait() if self.async_finish else ()
        from sglang.srt.managers.pb_oeplb import modern as _aero
        if _aero.layout_pending():
            payload = getattr(self, '_aero_layout_payload', None)
            self._aero_layout_payload = None
            _aero.consume_layout(payload)

        if isinstance(hidden_states, tuple):''')
    return {name:run.sha(path) for name,path in (('modern.py',modern),('controller.py',controller),('deepep.py',dispatcher))}
