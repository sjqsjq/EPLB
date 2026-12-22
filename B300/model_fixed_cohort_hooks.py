"""Read-only fixed-cohort evidence recorded outside the formal timing run."""
import hashlib
import json
import os
from pathlib import Path

import torch

root = Path(os.environ['B300_COHORT_TRACE'])
rank = None
stage = None
serial = None
current_layer = None
global_extend = False


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def emit(row):
    with (root / f'rank-{rank}.jsonl').open('a') as fp:
        fp.write(json.dumps(dict(cohort=stage, forward=serial, **row)) + '\n')


def layer_pre_hook(index):
    def hook(module, args):
        global current_layer
        current_layer = index
    return hook


def layer_hook(index):
    def hook(module, args, output):
        if stage is None or not stage.startswith('trace-'):
            return
        value = output[0] if isinstance(output, (tuple, list)) else output
        if torch.is_tensor(value):
            # Full activation digest and a bounded numerical sample, both private.
            flat = value.detach().reshape(-1)
            stride = max(1, flat.numel()//128)
            sample = flat[::stride][:128].float().cpu().tolist()
            emit(dict(kind='layer', layer=index, shape=list(value.shape), sha256=digest(value), sample=sample))
    return hook


def begin(runner, batch):
    global stage, rank, serial, current_layer, global_extend
    stage = None
    current_layer = None
    global_extend = False
    flag = root / 'cohort'
    if not flag.exists():
        return
    mode = batch.forward_mode
    global_extend = bool(batch.is_extend_in_batch)
    rank = torch.distributed.get_rank()
    serial = runner.forward_pass_id
    stage = flag.read_text().strip()
    tokens = batch.input_ids
    emit(dict(kind='batch', mode=str(mode), is_extend=mode.is_extend(), tokens=int(tokens.numel()), input_sha256=digest(tokens),
              lengths=batch.seq_lens.detach().cpu().tolist()))
    if stage.startswith('trace-') and not getattr(runner, '_cohort_hooks', False):
        layers = runner.model.model.layers
        for i, layer in enumerate(layers):
            layer.register_forward_pre_hook(layer_pre_hook(i))
            layer.register_forward_hook(layer_hook(i))
        runner._cohort_hooks = True


def route(layer, ids, weights, physical=False):
    if stage is None or not stage.startswith('trace-'):
        return
    if physical:
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        placement = get_global_expert_location_metadata().physical_to_logical_map_cpu
        if layer is None:
            layer = current_layer
        if layer is None:
            return
        selected = ids.detach().cpu().long()
        valid = selected >= 0
        logical = selected.clone()
        logical[valid] = placement[layer, selected[valid]].long()
    else:
        logical = ids
    emit(dict(kind='route', layer=layer, shape=list(ids.shape), route_sha256=digest(logical),
              weight_sha256=digest(weights), physical_sha256=digest(ids)))
