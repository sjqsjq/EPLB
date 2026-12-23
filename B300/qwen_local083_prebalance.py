"""Freeze a prebalance from a different historical token-length stream."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from qwen_near_evolving import windows, build_swap_plan, digest


def main(private, out, frozen):
    history = windows(private/'q235-near-capture-01')
    source = private/'q235-near-input-01'
    # The source and prospective measurement inputs must have disjoint full input hashes.
    import client
    a,_=client.prepare(source/'prover-1024-256-1.jsonl')
    b,_=client.prepare(source/'prover-1024-128-1.jsonl')
    if {m['input_sha256'] for m,_ in a} & {m['input_sha256'] for m,_ in b}:
        raise ValueError('Historical source and prospective measurement overlap')
    layout=np.tile(np.arange(128),(94,1))
    candidates=[]
    detail=[]
    for idx, raw, padded, blocks, samples in history[(256,4)]:
        for _ in range(3):
            layout=build_swap_plan(np.take_along_axis(padded,layout,axis=1),layout,8,blocks,300,1).placement.copy()
        for setting in ((128,8),(128,16)):
            rows=[]
            for window, r, p, block, count in history[setting]:
                plans=[build_swap_plan(np.take_along_axis(p,layout,axis=1),layout,8,block,300,t) for t in range(3)]
                distinct=len({repr(x.swaps) for x in plans})
                maps=len({digest(x.placement) for x in plans})
                for t,plan in enumerate(plans):
                    rows.append(dict(source_window=idx, length=setting[0],concurrency=setting[1],window=window,
                        samples=count,tolerance=t,steps=plan.steps,checks=plan.checks,planned_pairs=len(plan.swaps),
                        stop_reason=plan.stop_reason,distinct_plans=distinct,distinct_maps=maps,
                        start_sha=digest(layout),final_sha=digest(plan.placement)))
            n=len(rows)//3
            full=sum(r['distinct_plans']==r['distinct_maps']==3 for r in rows[::3])
            any_sep=sum(r['distinct_plans']>1 and r['distinct_maps']>1 for r in rows[::3])
            score=(full/n,any_sep/n)
            candidates.append((score,idx,setting,layout.copy(),full,any_sep,n,rows))
            detail.append(dict(source_window=idx,length=setting[0],concurrency=setting[1],windows=n,
                               fully_separated=full,any_separated=any_sep,start_sha=digest(layout)))
    score,idx,setting,layout,full,any_sep,n,rows=max(candidates,key=lambda x:x[0])
    if not full:
        raise ValueError('No fully separated independent-source placement')
    frozen.mkdir(parents=True,exist_ok=False)
    path=frozen/'initial.json'
    path.write_text(json.dumps({'physical_to_logical_map':layout.tolist()},separators=(',',':'))+'\n')
    choice=dict(source_length=256,source_concurrency=4,source_last_window=idx,
                per_source_window_replays=3,measurement_length=setting[0],measurement_concurrency=setting[1],
                source_measurement_exact_input_intersection=0,requests=1024,windows=n,
                fully_separated=full,any_separated=any_sep,initial_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                first_full_divergence=next(r['window'] for r in rows if r['distinct_plans']==r['distinct_maps']==3))
    (frozen/'choice.json').write_text(json.dumps(choice,indent=2)+'\n')
    out.mkdir(parents=True,exist_ok=False)
    for name,data in (('candidates.csv',detail),('windows.csv',rows)):
        with (out/name).open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    (out/'choice.json').write_text(json.dumps(choice,indent=2)+'\n')
    (out/'provenance.md').write_text(
        'Actual retained 256-token/C4 historical capture prefix, three deterministic production planner applications per source window with budget 300 and tolerance 1. '
        'The prospective 128-token stream has zero full-input digest overlap with the 256-token source stream, although underlying corpus is shared. '
        'Every candidate map depends only on the historical 256-token route records; selection uses separation on the retained 128-token route windows, not throughput or fitting the map to these windows. '
        'All three prospective arms use the same frozen map, 300-step budget and one-pair acceptance threshold. '
        'This CPU screen does not establish live divergence or online gain. No raw routes, individual request digests or maps exported.\n')
    print(json.dumps(choice),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True)
    a=p.parse_args()
    main(a.private,a.out,a.frozen)
