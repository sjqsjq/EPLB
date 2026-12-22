"""Bounded replay with actual DP-origin routing counts and checkpoint payload accounting."""
import argparse
import csv
import json
from pathlib import Path
import re
import struct

import numpy as np
import torch

from models import MODELS
from replay_routes import build_swap_plan, compute_headroom
from run import sha

CAPTURES = {'v3':'v3-native-capture','glm53':'glm53-capture-02','v41flash':'v41flash-capture-03'}
BUDGETS = (32,100,300)
FIT = 16


def actual_counts(folder, mid):
    spec=MODELS[mid]
    with (folder/'routes.jsonl').open() as fp:
        meta=json.loads(next(fp)); rows=[json.loads(line) for line in fp]
    shape=(spec.moe_layers,spec.experts)
    placement=np.tile(np.arange(spec.experts), (spec.moe_layers,1)) if meta['physical_to_logical']=='identity' else np.asarray(meta['physical_to_logical'])
    active=np.array([i for i in range(spec.moe_layers) if i+spec.dense_layers not in meta['hash_layers']])
    counts=np.zeros((len(rows),8,*shape),dtype=np.int64)
    expected={row['forward_id']:i for i,row in enumerate(rows)};seen=set()
    for path in sorted((folder/'recorder').glob('*.pt')):
        dump=torch.load(path,map_location='cpu',weights_only=True);record=dump['records']
        rank=record[0]['rank']
        if rank in seen or not np.array_equal(dump['last_physical_to_logical_map'][spec.dense_layers:].numpy(),placement):
            raise ValueError('Rank or placement mismatch')
        seen.add(rank);covered=set()
        for row in record:
            fid=row['forward_pass_id']
            if fid not in expected:continue
            if fid in covered or row['rank']!=rank or row['capture_mode'] not in ('EXTEND','IDLE'):
                raise ValueError('Invalid rank recording')
            covered.add(fid);x=row['global_physical_count'][spec.dense_layers:].numpy()
            if (x<0).any() or (x>row['capture_tokens']).any() or not np.all(x.sum(axis=1)==row['capture_tokens']*spec.top_k):
                raise ValueError('Invalid per-origin count')
            np.put_along_axis(counts[expected[fid],rank],placement,x,axis=1)
        if covered!=set(expected):raise ValueError('Missing recorded forward')
    if seen!=set(range(8)) or not np.array_equal(counts.sum(axis=1),np.asarray([r['counts'] for r in rows])):
        raise ValueError('Actual rank count sum differs from validated trace')
    return counts,placement,active,meta


def payload_sizes(model):
    # Read checkpoint tensor headers only. Stored FP8/FP4 weights and scales are exact
    # on-disk tensor payload sizes, distinct from aligned IPC/runtime packing cost.
    index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']; by_shard={};sizes={}
    regex=re.compile(r'(?:^|\.)layers\.(\d+)\.(?:mlp|ffn)\.experts\.(\d+)\.')
    for key,shard in index.items():
        match=regex.search(key)
        if match:by_shard.setdefault(shard,[]).append((key,(int(match[1]),int(match[2]))))
    for shard,keys in by_shard.items():
        with (model/shard).open('rb') as fp:
            n=struct.unpack('<Q',fp.read(8))[0]; header=json.loads(fp.read(n))
        for key,expert in keys:
            a,b=header[key]['data_offsets'];sizes[expert]=sizes.get(expert,0)+b-a
    return sizes


def metrics(origin_counts, placement):
    # DP origin equals EP rank in the audited native captures. Count routed expert assignments
    # to another rank; shared experts and collective overhead are absent from the capture.
    per_slot=np.take_along_axis(origin_counts,placement[None,:,:],axis=2)
    ranks=per_slot.reshape(8,placement.shape[0],8,-1).sum(axis=-1)
    local=sum(int(ranks[r,:,r].sum()) for r in range(8));total=int(ranks.sum())
    work=compute_headroom(per_slot.sum(axis=0),8,1)
    return int(work.gpu_loads.max(axis=1).sum()),float(work.ratios.max()),total-local,total


def report(root,out):
    private=(root/'private').resolve();rows=[]
    for mid,cap in CAPTURES.items():
        folder=private/cap;counts,placement,active,meta=actual_counts(folder,mid)
        totals=[counts[:FIT].sum(axis=0),counts[FIT:].sum(axis=0)];fit=totals[0].sum(axis=0)
        sizes=payload_sizes((root/'models'/mid).resolve())
        for budget in BUDGETS:
            plan=build_swap_plan(np.take_along_axis(fit[active],placement[active],axis=1),placement[active],8,1,budget)
            proposed=placement.copy();proposed[active]=plan.placement
            payload=0;known=True
            for swap in plan.swaps:
                layer=int(active[swap.layer_id])+MODELS[mid].dense_layers
                for expert in (swap.logical_a,swap.logical_b):
                    if (layer,expert) not in sizes:known=False
                    else:payload+=sizes[layer,expert]
            for name,part in zip(('fit','holdout'),totals):
                peak,ratio,remote,total=metrics(part,placement);new_peak,new_ratio,new_remote,_=metrics(part,proposed)
                rows.append(dict(model=mid,capture=cap,trace_sha256=sha(folder/'routes.jsonl'),scope='offline_planner_only',partition=name,
                                 actual_forwards=FIT if name=='fit' else len(counts)-FIT,budget=budget,planned_pairs=len(plan.swaps),search_steps=plan.steps,
                                 candidate_checks=plan.checks,baseline_token_peak_sum=peak,simulated_token_peak_sum=new_peak,
                                 peak_reduction_pct=100*(1-new_peak/peak),baseline_worst_ratio=ratio,simulated_worst_ratio=new_ratio,
                                 total_routed_assignments=total,baseline_remote_assignments=remote,simulated_remote_assignments=new_remote,
                                 remote_assignment_delta=new_remote-remote,planned_checkpoint_payload_bytes=payload if known else '',
                                 actual_migration=False))
    out.mkdir(parents=True,exist_ok=False)
    with (out/'summary.csv').open('x',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (out/'provenance.md').write_text('Actual original eight-rank native Prefill recorder from each model, validated by rank, forward, layout, per-origin counts and exact equality to the archived aggregate route trace. Plan only on first 16 forwards with 32/100/300 swap limits; use identical holdout forwards and fixed original layout. Token count proxy is used because no measured per-forward padding alignment is available. Remote assignment count refers to each selected expert on a destination EP rank different from its DP origin; this is a logical count, without packing, collective or link-time assumptions. Planned checkpoint payload sums exact selected expert weight/scale tensor lengths from actual safetensors headers for both experts of each planned swap; runtime IPC byte counts and transfer time can differ, and no migration was executed by this report. Missing stored tensor matches are left blank. No performance or latency claim.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('out',type=Path);a=parser.parse_args();report(a.root,a.out)
