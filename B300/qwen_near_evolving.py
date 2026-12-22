"""Replay frozen actual routing windows with evolving placements and threshold tracing."""
import argparse
from collections import Counter
import csv
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np
from sglang.srt.managers.pb_oeplb import paper_planner, paper_scheduler, rebalancer
from sglang.srt.managers.pb_oeplb.paper_planner import build_swap_plan, compute_headroom, _first_improvement
from sglang.srt.managers.pb_oeplb.paper_scheduler import PaperScheduler
from sglang.srt.managers.pb_oeplb.rebalancer import SwapOp

MIN_SWAPS=8
RANKS=8


def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()


def csv_write(path,rows):
    if rows:
        with path.open('x',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def windows(root):
    grouped={}
    with (root/'screen.csv').open() as fp:
        rows=[r for r in csv.DictReader(fp) if r['threshold']=='0']
    for row in rows:
        setting=(int(row['length']),int(row['concurrency']));idx=int(row['window'])
        with np.load(root/'windows'/f'{idx:04d}.npz',allow_pickle=False) as data:
            raw,padded,mapping,blocks,samples=(data[k].copy() for k in ('raw','padded','mapping','blocks','samples'))
        if (not np.all(mapping==np.arange(mapping.shape[1])) or raw.shape!=padded.shape or raw.shape!=mapping.shape
                or int(raw.sum())!=int(row['route_items']) or int(samples)!=int(row['samples'])):
            raise ValueError('Captured window differs from frozen Identity screen')
        grouped.setdefault(setting,[]).append((idx,raw,padded,blocks,int(samples)))
    if sum(map(len,grouped.values()))!=78:raise ValueError('Unexpected complete captured window count')
    return {k:sorted(v,key=lambda r:r[0]) for k,v in grouped.items()}


def trace(work,mapping,blocks,tolerance,budget):
    """Trace exact installed planner. Verify its ordered result against production."""
    stats=compute_headroom(work,RANKS,blocks,tolerance)
    rows=work.tolist();placement=mapping.copy();width=mapping.shape[1]//RANKS
    sizes=np.broadcast_to(blocks,(len(rows),)).tolist();loads=stats.gpu_loads.tolist();totals=[sum(r) for r in loads]
    queue=[(-float(stats.ratios[i]),int(i)) for i in np.flatnonzero(stats.eligible)];heapq.heapify(queue)
    swaps=[];steps=checks=0;initial=Counter();reentry=Counter();potential=Counter()
    def blocked(layer,event):
        event[layer]+=1
        # Isolate feasible extra exchanges at the exact blocked layer, ignoring
        # any competition from other layers for the global remaining budget.
        rr=rows[layer].copy();ll=loads[layer].copy();block=sizes[layer]
        while max(ll)-stats.lower_bounds[layer]>=block:
            candidate,_=_first_improvement(rr,ll,block)
            if candidate is None:break
            a,b,transfer,_=candidate;rr[a],rr[b]=rr[b],rr[a];ll[a//width]-=transfer;ll[b//width]+=transfer
            potential[layer]+=1
    for i in np.flatnonzero((stats.remaining_blocks>0)&~stats.eligible):blocked(int(i),initial)
    while queue and steps<budget:
        neg_ratio,layer=heapq.heappop(queue);steps+=1
        rr,ll,ids=rows[layer],loads[layer],placement[layer];block=sizes[layer]
        candidate,n=_first_improvement(rr,ll,block);checks+=n
        if candidate is None:continue
        a,b,transfer,peak=candidate;heavy,light=a//width,b//width
        swaps.append(SwapOp(layer,a,b,heavy,light,int(ids[a]),int(ids[b]),-neg_ratio))
        ids[a],ids[b]=ids[b],ids[a];rr[a],rr[b]=rr[b],rr[a];ll[heavy]-=transfer;ll[light]+=transfer
        remaining=peak-stats.lower_bounds[layer]
        if remaining>=(tolerance+1)*block:heapq.heappush(queue,(-peak*RANKS/totals[layer],layer))
        elif remaining>=block:blocked(layer,reentry)
    expected=build_swap_plan(work,mapping,RANKS,blocks,budget,tolerance)
    if swaps!=expected.swaps or steps!=expected.steps or checks!=expected.checks or not np.array_equal(placement,expected.placement):
        raise ValueError('Instrumented search diverged from actual installed planner')
    return expected,initial,reentry,potential


def replay_setting(setting,records,mode,budget,rows,layers,finals,divergence,maps):
    identity=np.tile(np.arange(records[0][1].shape[1]),(records[0][1].shape[0],1));length,concurrency=setting
    start=identity.copy();initial_window=None;initial_swaps=0
    schedulers=[PaperScheduler(RANKS,16,8) for _ in range(3)]
    if mode=='prebalanced':
        initial_window,raw,padded,blocks,samples=records[0]
        stat=compute_headroom(padded,RANKS,blocks,1)
        for s in schedulers:s.evaluate(raw,stat.normalized,samples,False)
        p=build_swap_plan(padded,identity,RANKS,blocks,300,1)
        if len(p.swaps)>=MIN_SWAPS:start=p.placement.copy();initial_swaps=len(p.swaps)
        records=records[1:]
    placements=[start.copy() for _ in range(3)]
    first_plan=first_layout=None
    totals=[Counter() for _ in range(3)];layer_totals=[{} for _ in range(3)]
    for idx,raw,padded,blocks,samples in records:
        plan_ids=[];layout_ids=[]
        for tolerance in range(3):
            prior=identity.copy() if mode=='cold_relaxed' else placements[tolerance]
            work=np.take_along_axis(padded,prior,axis=1)
            stat=compute_headroom(work,RANKS,blocks,tolerance)
            # Cold relaxed is the direct per-window counterfactual for the cold
            # screen. The other two modes use the original policy and fixed samples.
            decision=schedulers[tolerance].evaluate(raw,stat.normalized,samples,False)
            apply_policy=mode!='cold_relaxed'
            should_plan=decision.should_plan if apply_policy else bool(samples)
            if should_plan:
                plan,initial,reentry,potential=trace(work,prior,blocks,tolerance,budget)
                base=build_swap_plan(work,prior,RANKS,blocks,budget,0)
            else:plan=base=None;initial=reentry=potential=Counter()
            swaps=len(plan.swaps) if plan else 0
            accepted=should_plan and swaps>=MIN_SWAPS
            reason=plan.stop_reason if plan else 'policy_skip'
            if should_plan and not stat.eligible.any():reason='eligibility_skip'
            elif should_plan and plan is None:raise AssertionError('missing search')
            after=plan.placement.copy() if accepted else prior.copy()
            if mode!='cold_relaxed':placements[tolerance]=after
            order=hashlib.sha256(repr(plan.swaps if plan else []).encode()).hexdigest()
            layout_ids.append(digest(after));plan_ids.append(order)
            actual=Counter(op.layer_id for op in plan.swaps) if plan else Counter()
            counterfactual=Counter(op.layer_id for op in base.swaps) if base else Counter()
            for layer in sorted(set(initial)|set(reentry)|set(actual)|set(counterfactual)):
                values=layer_totals[tolerance].setdefault(layer,Counter());values.update(initial_skips=initial[layer],reentry_stops=reentry[layer],potential_extra_swaps=potential[layer],planned_swaps=actual[layer],same_start_zero_swaps=counterfactual[layer],signed_fewer_swaps=counterfactual[layer]-actual[layer],accepted_swaps=actual[layer] if accepted else 0)
            totals[tolerance].update(windows=1,searches=int(should_plan and stat.eligible.any()),policy_skips=int(not should_plan),eligibility_skips=int(should_plan and not stat.eligible.any()),min_swap_skips=int(should_plan and stat.eligible.any() and not accepted),accepted_plans=int(accepted),accepted_swaps=swaps if accepted else 0,planned_swaps=swaps,initial_skips=sum(initial.values()),reentry_stops=sum(reentry.values()),potential_extra_swaps=sum(potential.values()),signed_fewer_swaps=sum(counterfactual.values())-swaps)
            totals[tolerance][reason]+=1
            rows.append(dict(mode=mode,length=length,concurrency=concurrency,budget=budget,window=idx,tolerance=tolerance,samples=samples,policy_state=decision.state,should_plan=should_plan,headroom=stat.normalized,eligible_layers=int(stat.eligible.sum()),steps=plan.steps if plan else 0,planned_swaps=swaps,accepted=accepted,accepted_swaps=swaps if accepted else 0,reason=reason,min_swap_skip=bool(should_plan and stat.eligible.any() and not accepted),initial_skips=sum(initial.values()),reentry_stops=sum(reentry.values()),potential_extra_swaps=sum(potential.values()),same_start_zero_swaps=sum(counterfactual.values()),signed_fewer_swaps=sum(counterfactual.values())-swaps,prior_layout_sha256=digest(prior),ordered_plan_sha256=order,accepted_layout_sha256=digest(after)))
        if first_plan is None and len(set(plan_ids))>1:first_plan=idx
        if first_layout is None and len(set(layout_ids))>1:first_layout=idx
    for t in range(3):
        for l,c in sorted(layer_totals[t].items()):layers.append(dict(mode=mode,length=length,concurrency=concurrency,budget=budget,tolerance=t,layer=l,**c))
        final=placements[t] if mode!='cold_relaxed' else identity
        # Cold relaxed has no evolving final map: each window stores its own
        # accepted map digest in the detailed window evidence.
        item=dict(mode=mode,length=length,concurrency=concurrency,budget=budget,tolerance=t,initial_window=initial_window,initial_swaps=initial_swaps,final_layout_sha256=digest(final) if mode!='cold_relaxed' else None,changed_slots=int((final!=identity).sum()) if mode!='cold_relaxed' else None,**{k:totals[t][k] for k in ('windows','searches','policy_skips','eligibility_skips','min_swap_skips','accepted_plans','accepted_swaps','planned_swaps','initial_skips','reentry_stops','potential_extra_swaps','signed_fewer_swaps')},budget_stops=totals[t]['budget'],threshold_stops=totals[t]['threshold'],no_candidate_stops=totals[t]['no_candidate'])
        finals.append(item)
        if mode!='cold_relaxed':
            maps.append(dict(mode=mode,length=length,concurrency=concurrency,tolerance=t,physical_to_logical=final.tolist(),sha256=digest(final)))
    divergence.append(dict(mode=mode,length=length,concurrency=concurrency,budget=budget,initial_window=initial_window,initial_swaps=initial_swaps,first_plan_divergence=first_plan,first_accepted_layout_divergence=first_layout,distinct_final_layouts=len({digest(p) for p in placements}) if mode!='cold_relaxed' else None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    rows=[];layers=[];finals=[];divergence=[];maps=[]
    for setting,records in windows(a.capture).items():
        for mode,budget in (('evolving',300),('prebalanced',300),('cold_relaxed',3000),('evolving_relaxed',3000)):
            replay_setting(setting,records,mode,budget,rows,layers,finals,divergence,maps)
    csv_write(a.out/'windows.csv',rows);csv_write(a.out/'layers.csv',layers);csv_write(a.out/'summary.csv',finals);csv_write(a.out/'divergence.csv',divergence)
    (a.out/'final_layouts.json').write_text(json.dumps(maps,separators=(',',':'))+'\n')
    (a.out/'provenance.md').write_text('Actual retained 78 short single-domain Identity-layout NPZ windows, grouped by six settings in chronological order; the original boundary-window exclusions are preserved. Evolving modes remap the same captured logical expert counts into each previous accepted layout, use the original PaperScheduler headroom and state gates, 8-pair minimum, and assume accepted plans take effect before the next captured window. Captured sample counts remain fixed and migration timing is absent; Scope is a fixed-sample CPU counterfactual. Common prebalance uses the earliest retained actual window with tolerance 1 and budget 300, then excludes it from the comparison. Relaxed budget 3000 is a separate diagnostic; cold_relaxed resets each window and bypasses the scheduler to match the original cold screen. Per-layer initial and reentry tolerance gates count direct blocked opportunities. Potential extra exchanges follow the same layer first-improvement rule without competing for the global budget. Signed fewer swaps compares each search with tolerance 0 on the very same starting layout under the same budget. The instrumented planner checks its complete ordered result, steps, checks and final mapping against the installed production planner. Only computed layout permutations, aggregate counts and plan digests are exported; original raw/padded routing counts stay private.\n')
    hashes={Path(module.__file__).name:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() for module in (paper_planner,paper_scheduler,rebalancer)}
    with (a.out/'provenance.md').open('a') as fp:
        fp.write('\nActual threshold implementation checkout 4c6975e. Runtime source SHA256 '+json.dumps(hashes,sort_keys=True)+'. Capture screen SHA256 '+hashlib.sha256((a.capture/'screen.csv').read_bytes()).hexdigest()+'.\n')
    print('Replay complete',len(rows),'window/threshold records',len(layers),'layer totals',len(finals),'setting/threshold summaries')
