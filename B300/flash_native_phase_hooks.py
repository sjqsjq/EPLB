"""Bounded current-stream timing of actual native Flash normal-DeepEP forwards."""
import json
import os
from pathlib import Path

import torch

ROOT = Path(os.environ.get('B300_FLASH_PHASE_DIR', '/nonexistent'))
SKIP = 4
TAKE = 12
seen = 0
active = None
layer = None
records = []
written = False


def event():
    value = torch.cuda.Event(enable_timing=True)
    value.record()
    return value, torch.cuda.current_stream().cuda_stream


def begin(batch):
    global seen, active, layer
    active = None
    layer = None
    if written or not (ROOT/'measure').is_file() or not batch.is_extend_in_batch:
        return
    seen += 1
    if seen <= SKIP:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Phase diagnostic requires eager prefill')
    tokens = list(batch.global_num_tokens_cpu or [])
    if len(tokens) != 8:
        raise RuntimeError('Expected actual eight-origin forward geometry')
    active = dict(forward=seen, global_tokens=tokens, local_mode=str(batch.forward_mode),
                  layers={}, start=event())


def set_layer(physical_layer):
    global layer
    if active is not None:
        layer = int(physical_layer)


def dispatch_start(rows):
    if active is None:
        return
    if layer is None or layer in active['layers']:
        raise RuntimeError('Missing or repeated actual physical MoE layer')
    active['layers'][layer] = dict(source_rows=int(rows), dispatch_start=event())


def dispatch_ready(received):
    if active is not None:
        entry = active['layers'][layer]
        entry['received_aligned'] = sum(received)
        entry['positive_experts'] = sum(n > 0 for n in received)
        entry['local_experts'] = len(received)
        entry['dispatch_ready'] = event()


def experts_ready():
    if active is not None:
        active['layers'][layer]['experts_ready'] = event()


def combine_ready():
    if active is not None:
        active['layers'][layer]['combine_ready'] = event()


def elapsed(a, b):
    if a[1] != b[1]:
        raise RuntimeError('Phase event boundaries are on different CUDA streams')
    return a[0].elapsed_time(b[0])


def end():
    global active, written
    if active is None:
        return
    active['end'] = event()
    if set(active['layers']) != set(range(40)):
        raise RuntimeError('Missing actual routed physical layers')
    records.append(active)
    active = None
    if len(records) != TAKE:
        return
    # Only one explicit synchronization, after all bounded forward events have
    # been recorded. This diagnostic does not use client time as performance evidence.
    records[-1]['end'][0].synchronize()
    output = []
    for record in records:
        full = elapsed(record['start'], record['end'])
        for physical, entry in sorted(record['layers'].items()):
            ds, dr, er, cr = (entry[k] for k in ('dispatch_start','dispatch_ready','experts_ready','combine_ready'))
            if any(boundary[1] != record['start'][1] for boundary in (ds, dr, er, cr)):
                raise RuntimeError('Phase intervals differ from model forward CUDA stream')
            output.append(dict(forward=record['forward'], global_tokens=record['global_tokens'],
                local_mode=record['local_mode'], physical_layer=physical, source_rows=entry['source_rows'],
                received_aligned=entry['received_aligned'], positive_experts=entry['positive_experts'],
                local_experts=entry['local_experts'], full_forward_ms=full,
                dispatch_ms=elapsed(ds,dr), experts_interval_ms=elapsed(dr,er), combine_ms=elapsed(er,cr)))
    rank = torch.distributed.get_rank()
    with (ROOT/f'rank-{rank}.json').open('x') as fp:
        json.dump(output, fp)
    records.clear()
    written = True
