"""Audit stopping tolerance against actual captured layer routes and measured exchange timings."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch
from sglang.srt.managers.pb_oeplb import paper_planner
from sglang.srt.managers.pb_oeplb.paper_planner import build_swap_plan, compute_headroom

RANKS=8
BLOCK=128
EXPERTS=128


def records(path):
    with path.open() as fp:return [json.loads(line) for line in fp]


def write(path,rows):
    if rows:
        with path.open('x',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def load_raw(folder,layer,sample):
    counts=torch.zeros(EXPERTS,dtype=torch.int64)
    for rank in range(RANKS):
        item=torch.load(folder/f'layer{layer}-f{sample}-r{rank}.pt',map_location='cpu',weights_only=True)
        ids=item['ids'].long()
        if ids.shape!=item['gates'].shape or ids.ndim!=2 or ids.shape[1]!=8 or ((ids<-1)|(ids>=EXPERTS)).any():
            raise ValueError('Unexpected actual recorded top-k')
        counts+=torch.bincount(ids[ids>=0],minlength=EXPERTS)
    return counts.numpy()


def peak(row):return int(row.reshape(RANKS,-1).sum(axis=1).max())


def skew(row):return peak(row)/(row.sum()/RANKS)


def plan_digest(plan):return hashlib.sha256(repr(plan.swaps).encode()).hexdigest()


def audit_sample(folder,session,sample_info,measured,plans,swaps,omitted):
    layer,sample=sample_info['layer'],sample_info['sample']
    raw=load_raw(folder,layer,sample)
    if raw.sum()!=sample_info['routes'] or raw.sum()!=8*sample_info['global_tokens']:
        raise ValueError('Raw counts differ from actual captured forward')
    padded=((raw+BLOCK-1)//BLOCK)*BLOCK
    if not math.isclose(skew(raw),sample_info['raw_skew'],rel_tol=1e-12) or not math.isclose(skew(padded),sample_info['padded_skew'],rel_tol=1e-12):
        raise ValueError('Captured initial raw/padded skew differs')
    identity=np.arange(EXPERTS)[None,:]
    baseline=build_swap_plan(padded[None,:],identity,RANKS,BLOCK,300,0)
    if len(baseline.swaps)!=sample_info['planned_swaps'] or baseline.steps!=sample_info['steps'] or baseline.stop_reason!=sample_info['stop_reason']:
        raise ValueError('Recomputed tolerance-zero plan differs from measured layer replay')
    cohort='matched' if session=='matched' else 'original'
    meta=dict(cohort=cohort,session=session,layer=layer,sample=sample,actual_forward_tokens=sample_info['global_tokens'])
    current=identity.copy();placements=[current.copy()];base_swaps=[]
    for index,op in enumerate(baseline.swaps,1):
        a,b=op.phys_slot_a,op.phys_slot_b
        if (current[0,a],current[0,b])!=(op.logical_a,op.logical_b):raise ValueError('Incorrect ordered prefix')
        raw_before=raw[current[0]];pad_before=padded[current[0]]
        head=compute_headroom(pad_before[None,:],RANKS,BLOCK,0)
        current[0,a],current[0,b]=current[0,b],current[0,a]
        placements.append(current.copy());raw_after=raw[current[0]];pad_after=padded[current[0]]
        rs=measured[index]
        if len(rs)!=6 or {r['repeat'] for r in rs}!=set(range(6)):raise ValueError('Measured pair lacks six AB/BA repeats')
        for r in rs:
            vals={'raw_peak_before':peak(raw_before),'raw_peak_after':peak(raw_after),'padded_peak_before':peak(pad_before),'padded_peak_after':peak(pad_after),
                  'raw_before':skew(raw_before),'raw_after':skew(raw_after),'padded_before':skew(pad_before),'padded_after':skew(pad_after)}
            if any(not math.isclose(r[k],v,rel_tol=1e-12) for k,v in vals.items()):raise ValueError('Actual measured adjacent layout differs from recomputed plan')
        wall=[r['wall_saving_us'] for r in rs];cuda=[r['cuda_saving_us'] for r in rs]
        info=dict(**meta,swap=index,phys_slot_a=a,phys_slot_b=b,logical_a=op.logical_a,logical_b=op.logical_b,
                  remaining_whole_blocks_before=int(head.remaining_blocks[0]),remaining_whole_blocks_after=int(compute_headroom(pad_after[None,:],RANKS,BLOCK,0).remaining_blocks[0]),
                  raw_peak_before=peak(raw_before),raw_peak_after=peak(raw_after),padded_peak_before=peak(pad_before),padded_peak_after=peak(pad_after),
                  raw_skew_before=skew(raw_before),raw_skew_after=skew(raw_after),padded_skew_before=skew(pad_before),padded_skew_after=skew(pad_after),
                  final_step=index==len(baseline.swaps),repeats=6,measured_median_wall_saving_us=statistics.median(wall),measured_median_cuda_saving_us=statistics.median(cuda),
                  positive_repeats=sum(x>0 for x in wall),negative_repeats=sum(x<0 for x in wall))
        swaps.append(info);base_swaps.append(info)
    if set(measured)!=set(range(1,len(baseline.swaps)+1)) or not np.array_equal(current,baseline.placement):raise ValueError('Measured full baseline plan incomplete')
    for tolerance in (0,1,2):
        plan=build_swap_plan(padded[None,:],identity,RANKS,BLOCK,300,tolerance)
        count=len(plan.swaps)
        if plan.swaps!=baseline.swaps[:count] or not np.array_equal(plan.placement,placements[count]):raise ValueError('Unexpected non-prefix tolerance behavior for a single layer')
        last_raw=raw[plan.placement[0]];last_padded=padded[plan.placement[0]]
        skipped=base_swaps[count:]
        plans.append(dict(**meta,tolerance=tolerance,budget=300,ordered_prefix_of_zero=True,ordered_plan_sha256=plan_digest(plan),swaps=count,steps=plan.steps,checks=plan.checks,failed_search_steps=plan.steps-count,failed_search_steps_saved_vs_zero=(baseline.steps-len(baseline.swaps))-(plan.steps-count),
            steps_saved_vs_zero=baseline.steps-plan.steps,checks_saved_vs_zero=baseline.checks-plan.checks,omitted_swaps=len(skipped),stop_reason=plan.stop_reason,residual_eligible=plan.residual_eligible,
            remaining_whole_blocks=int(compute_headroom(last_padded[None,:],RANKS,BLOCK,0).remaining_blocks[0]),initial_raw_peak=peak(raw),initial_padded_peak=peak(padded),
            final_raw_peak=peak(last_raw),final_padded_peak=peak(last_padded),final_padded_peak_excess_vs_zero=peak(last_padded)-peak(padded[baseline.placement[0]])))
        for item in skipped:omitted.append(dict(tolerance=tolerance,**item))


def aggregate(plans,omitted):
    result=[]
    for cohort in ('original','matched'):
        all_rows=[r for r in plans if r['cohort']==cohort];strata=['all']+sorted({r['actual_forward_tokens'] for r in all_rows})
        for size in strata:
            for tolerance in (0,1,2):
                ps=[r for r in all_rows if r['tolerance']==tolerance and (size=='all' or r['actual_forward_tokens']==size)]
                ds=[r for r in omitted if r['cohort']==cohort and r['tolerance']==tolerance and (size=='all' or r['actual_forward_tokens']==size)]
                stops=Counter(r['stop_reason'] for r in ps);wall=[r['measured_median_wall_saving_us'] for r in ds]
                result.append(dict(cohort=cohort,actual_forward_tokens=size,tolerance=tolerance,independent_layer_inputs=len(ps),swaps=sum(r['swaps'] for r in ps),steps=sum(r['steps'] for r in ps),checks=sum(r['checks'] for r in ps),failed_search_steps=sum(r['failed_search_steps'] for r in ps),failed_search_steps_saved_vs_zero=sum(r['failed_search_steps_saved_vs_zero'] for r in ps),steps_saved_vs_zero=sum(r['steps_saved_vs_zero'] for r in ps),checks_saved_vs_zero=sum(r['checks_saved_vs_zero'] for r in ps),omitted_swaps=len(ds),
                    omitted_positive_wall_pairs=sum(x>0 for x in wall),omitted_negative_wall_pairs=sum(x<0 for x in wall),omitted_zero_wall_pairs=sum(x==0 for x in wall),omitted_mean_measured_median_wall_us=statistics.mean(wall) if wall else None,
                    omitted_sum_pair_medians_wall_us=sum(wall),omitted_sum_pair_medians_cuda_us=sum(r['measured_median_cuda_saving_us'] for r in ds),
                    mean_final_padded_peak=statistics.mean(r['final_padded_peak'] for r in ps),mean_final_padded_peak_excess_vs_zero=statistics.mean(r['final_padded_peak_excess_vs_zero'] for r in ps),
                    threshold_stops=stops['threshold'],no_candidate_stops=stops['no_candidate'],budget_stops=stops['budget']))
    return result


def audit(private,out):
    plans=[];swaps=[];omitted=[];sources={}
    for session in ('first','rest','matched'):
        folder=private/f'q235-near-layer-{session}-01';samples=records(folder/'samples.jsonl');pairs=records(folder/'pairs.jsonl');checked=records(folder/'checked.jsonl')
        if len(samples)!=len(checked) or any(not r['restored'] or r['rank_count']!=8 or r['alignment']!=BLOCK for r in checked):raise ValueError('Actual layer/weight verification incomplete')
        manifest=json.loads((folder/'manifest.json').read_text());sources[session]=manifest['code_sha']
        groups=defaultdict(lambda:defaultdict(list))
        for row in pairs:groups[row['layer'],row['sample']][row['swap']].append(row)
        for sample in samples:audit_sample(folder,session,sample,groups[sample['layer'],sample['sample']],plans,swaps,omitted)
    if len(plans)!=180 or len(swaps)!=180:raise ValueError('Expected 60 actual layer inputs and 180 measured adjacent pairs')
    out.mkdir(parents=True,exist_ok=False);write(out/'plans.csv',plans);write(out/'swaps.csv',swaps);write(out/'omitted.csv',omitted);write(out/'summary.csv',aggregate(plans,omitted))
    planner_sha=hashlib.sha256(Path(paper_planner.__file__).read_bytes()).hexdigest()
    (out/'provenance.md').write_text(f"Actual saved eight-rank top-k IDs from 12 original and 48 matched four-layer inputs, all recorded original Identity layouts and 128 expert-row alignment. Per-expert raw counts are independently reaggregated; 8×actual global tokens and initial skew checked. The exact installed patched planner ({planner_sha}) is called for tolerance 0/1/2, fixed budget 300, one block minimum exchange gain, independently for one layer and one captured forward. Tolerance-zero ordered exchange sequence, count, steps, stop reason and every raw/padded peak are checked against the actual six-repetition timing records. Every 1/2 plan is verified as the exact ordered prefix of the 0 plan. Failed search steps are steps minus accepted ordered swaps; candidate checks remain a distinct planner count. Each omitted suffix exchange carries the actual measured six-pair median wall/CUDA saving and sign/repeat counts. Sum of omitted pair medians is a descriptive sum of layer time observations; scope is measured adjacent-layout layer replay plus CPU planner counterfactual. The 94-layer shared-budget evolving replay and live service throughput have independent archives. Original and matched cohorts and actual token strata remain separate. Actual layer capture source commits {sources}. Raw top-k, hidden states, gate coefficients and individual request records remain private.\n")
    print('Checked plans',len(plans),'measured baseline swaps',len(swaps),'omitted records',len(omitted))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--private',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(4);audit(a.private,a.out)
