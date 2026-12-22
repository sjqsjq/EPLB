"""Private full operands for GLM's one actual moved-layer cohort."""
import json
import os
from pathlib import Path

import torch
from . import cohort_trace as trace


def record_plan(op):
    if os.getenv('B300_MOVED_OPERANDS')!='1':return
    rank=torch.distributed.get_rank()
    record=dict(layer=int(op.layer_id),slot_a=int(op.phys_slot_a),slot_b=int(op.phys_slot_b),
                logical_a=int(op.logical_a),logical_b=int(op.logical_b),rank_a=int(op.rank_a),rank_b=int(op.rank_b))
    (trace.root/f'moved-plan-rank-{rank}.json').write_text(json.dumps(record))


def target(layer):
    if os.getenv('B300_MOVED_OPERANDS')!='1' or trace.stage!='trace-9' or not trace.global_extend:return False
    explicit=os.getenv('B300_COHORT_OPERAND_LAYER')
    plan=trace.root/f'moved-plan-rank-{trace.rank}.json'
    selected=int(explicit) if explicit is not None else json.loads(plan.read_text())['layer'] if plan.exists() else -1
    return layer==selected


def save(kind,obj):
    path=trace.root/f'moved-{trace.stage}-{trace.serial}-{trace.rank}-{kind}.pt'
    with path.open('xb') as fp:torch.save(obj,fp)


def inputs(layer,hidden,ids,weights):
    if not target(layer):return
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    mapping=get_global_expert_location_metadata().physical_to_logical_map_cpu[layer].long().cpu()
    physical=ids.detach().cpu().long();valid=physical>=0
    logical=physical.clone();logical[valid]=mapping[physical[valid]]
    save('source',dict(hidden=hidden.detach().cpu(),physical=physical,logical=logical,
                       weights=weights.detach().cpu(),mapping=mapping,layer=layer))


def native_local(layer,rows,ids,weights,index,partial):
    if not target(layer):return
    valid=ids>=0;active=rows.index_select(0,index[valid].long())
    save('local',dict(ids=ids.detach().cpu(),weights=weights.detach().cpu(),active=active.detach().cpu(),partial=partial.detach().cpu()))


def native_combined(layer,output):
    if target(layer):save('native-combined',output.detach().cpu())


def observer(layer,contributions):
    if not target(layer):return None
    def observe(event,*values):
        if event=='native_current':
            partial,combined=values
            native_local(layer,contributions.experts,contributions.local_ids,contributions.local_weights,contributions.output_index,partial)
            native_combined(layer,combined)
        elif event=='original_partial':
            original_rank,partial=values
            if partial.numel():save(f'original-partial-{original_rank}',partial.detach().cpu())
        elif event=='reconstructed':
            result,slots=values
            save('reconstructed',dict(output=result.detach().cpu(),slots=slots.detach().cpu()))
    return observe
