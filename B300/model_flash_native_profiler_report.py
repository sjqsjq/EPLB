"""Actual profiler step GPU intervals, preserving rank identity and cross-stream overlap."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import median

from model_flash_native_profiler_pair import paths,assess
from model_formal_arm_report import write_csv,evidence
import run


def merged(intervals):
    result=[]
    for start,end in sorted(intervals):
        if result and start<=result[-1][1]:result[-1]=(result[-1][0],max(end,result[-1][1]))
        else:result.append((start,end))
    return result


def duration(intervals):return sum(b-a for a,b in merged(intervals))/1000


def category(name):
    lower=name.lower()
    if (('deep_ep' in lower or 'deepep' in lower or 'intranode::' in lower) and any(k in lower for k in ('dispatch','combine','notify','layout'))):return 'communication'
    if 'ep_scatter' in lower or 'ep_gather' in lower:return 'expert_permutation'
    # Actual served expert kernels are FP8 activation / FP4 weight M-grouped contiguous.
    # The installed deep_gemm/common/types.cuh defines MGroupedContiguous = 1.
    if ('deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl' in lower and
            '(deep_gemm::gemmtype)1,' in lower and
            ('4608u, 5120u,' in lower or '5120u, 2304u,' in lower)):
        return 'expert_grouped_gemm'
    if 'grouped' in lower and ('gemm' in lower or 'deep_gemm' in lower):return 'expert_grouped_gemm'
    return 'other'


def arg_value(event,key):
    return next((v for k,v in event.get('args',{}).items() if k.lower().replace(' ','_')==key),None)


def read_trace(path,rank):
    with gzip.open(path,'rt') as fp:events=json.load(fp)['traceEvents']
    spans=[]
    for event in events:
        name=event.get('name','');match=re.search(r'step\[([A-Z_]+) bs=(\d+).*?forward_id=(\d+)\]',name)
        if not match or event.get('ph')!='X' or event.get('cat')=='gpu_user_annotation':continue
        if 'ts' not in event or 'dur' not in event:continue
        spans.append(dict(id=int(match[3]),stage=match[1],bs=int(match[2]),geometry=re.sub(r' forward_id=\d+','',name),
            begin=event['ts'],end=event['ts']+event['dur'],tid=event.get('tid')))
    spans.sort(key=lambda s:s['begin'])
    if len({s['id'] for s in spans})!=len(spans):raise ValueError('Actual profiler step IDs are not unique')
    starts=[s['begin'] for s in spans]
    correlation={};external=defaultdict(set)
    for event in events:
        if event.get('ph')!='X' or 'ts' not in event:continue
        pos=bisect_right(starts,event['ts'])-1
        if pos<0 or event['ts']>spans[pos]['end']:continue
        step=spans[pos]['id'];cat=event.get('cat','')
        if cat in ('cuda_runtime','cuda_driver'):
            value=arg_value(event,'correlation')
            if value is not None:correlation[value]=step
        if cat in ('cpu_op','user_annotation','cuda_runtime','cuda_driver'):
            value=arg_value(event,'external_id')
            if value is not None:external[value].add(step)
    intervals=defaultdict(lambda:defaultdict(list));names=Counter();total=assigned=0
    for event in events:
        if event.get('cat')!='kernel' or event.get('ph')!='X':continue
        total+=1;name=event.get('name','');kind=category(name)
        c=correlation.get(arg_value(event,'correlation'));external_steps=external.get(arg_value(event,'external_id'),set())
        e=next(iter(external_steps)) if len(external_steps)==1 else None
        if c is not None and e is not None and c!=e:continue
        step=c if c is not None else e
        if step is None:continue
        a=event['ts'];b=a+event['dur'];intervals[step][kind].append((a,b));names[(kind,name)]+=1;assigned+=1
    rows=[]
    for step in spans:
        groups=intervals[step['id']];all_intervals=[v for values in groups.values() for v in values]
        if not all_intervals:continue
        span=(max(b for _,b in all_intervals)-min(a for a,_ in all_intervals))/1000
        expert=groups['expert_grouped_gemm'];communication=groups['communication'];permutation=groups['expert_permutation']
        expert_ms=duration(expert);comm_ms=duration(communication)
        rows.append(dict(rank=rank,actual_forward_id=step['id'],actual_stage=step['stage'],actual_batch_size=step['bs'],actual_step_geometry=step['geometry'],
            actual_assigned_kernel_count=len(all_intervals),actual_gpu_span_ms=span,actual_all_kernel_union_ms=duration(all_intervals),
            actual_grouped_expert_union_ms=expert_ms,actual_communication_union_ms=comm_ms,actual_expert_permutation_union_ms=duration(permutation),
            actual_grouped_expert_communication_overlap_ms=max(0,expert_ms+comm_ms-duration(expert+communication)),
            actual_other_kernel_union_ms=duration(groups['other'])))
    return rows,names,dict(rank=rank,actual_step_spans=len(spans),actual_gpu_kernel_events=total,actual_assigned_gpu_kernels=assigned)


def arm_report(root,arm,out):
    _,_,folder=paths(root);dest=folder/arm
    if not assess(root,arm):raise ValueError('Actual native profiler gate failed')
    out.mkdir(parents=True,exist_ok=False);rows=[];names=Counter();coverage=[]
    for path in sorted((dest/'traces').glob('*.trace.json.gz')):
        rank=int(re.search(r'EP-(\d+)',path.name)[1]);r,n,c=read_trace(path,rank);rows.extend(r);names.update(n);coverage.append(c)
    groups=defaultdict(list)
    for row in rows:groups[row['actual_forward_id']].append(row)
    complete=[]
    for fid,ranks in sorted(groups.items()):
        if {r['rank'] for r in ranks}!=set(range(8)) or not any(r['actual_stage']=='EXTEND' for r in ranks):continue
        slow=max(ranks,key=lambda r:r['actual_gpu_span_ms']);complete.append(dict(slow,actual_geometry_all_ranks=' | '.join(r['actual_step_geometry'] for r in sorted(ranks,key=lambda r:r['rank']))))
    write_csv(out/'rank-step.csv',rows);write_csv(out/'slowest-prefill-step.csv',complete);write_csv(out/'trace-coverage.csv',coverage)
    write_csv(out/'kernel-categories.csv',[dict(category=kind,kernel_name=name,assigned_occurrences=count) for (kind,name),count in sorted(names.items())])
    write_csv(out/'summary.csv',[dict(arm=arm,actual_complete_prefill_steps=len(complete),actual_gpu_kernels=sum(c['actual_gpu_kernel_events'] for c in coverage),
        actual_assigned_gpu_kernels=sum(c['actual_assigned_gpu_kernels'] for c in coverage),actual_expert_grouped_occurrences=sum(v for (k,_),v in names.items() if k=='expert_grouped_gemm'),
        actual_communication_occurrences=sum(v for (k,_),v in names.items() if k=='communication'))])
    ranks,_=evidence(dest,'static' if arm=='static' else 'identity');write_csv(out/'rank-evidence.csv',ranks)
    run.write(out/'gate.json',run.read(dest/'gate.json'));run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Actual built-in native Flash profiler trace, no new model source hooks. GPU kernels are assigned '
        'to annotated model forward spans through actual CUDA runtime correlation or unambiguous external IDs. Unassigned/conflicting '
        'events are retained as coverage counts; no time-window membership is inferred for them. Per-rank GPU span and unions retain '
        'cross-stream overlap; expert classification includes the actual DeepGEMM FP8/FP4 MGroupedContiguous (enum value 1) shapes N4608/K5120 and N5120/K2304, corroborated by installed deep_gemm/common/types.cuh. Communication kernels are classified by actual names, and unclassified kernels remain other. '
        'Slowest rank is selected by its own complete associated-kernel span. Instrumented short request throughput is not a paper result.\n')
    return complete


def pair(root,out):
    from tempfile import TemporaryDirectory
    _,_,folder=paths(root);out.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(dir=folder) as tmp:
        a=arm_report(root,'identity',Path(tmp)/'identity');b=arm_report(root,'static',Path(tmp)/'static')
        context(Path(tmp)/'identity',Path(tmp)/'static',out)
    rows=[]
    metrics=('actual_gpu_span_ms','actual_all_kernel_union_ms','actual_grouped_expert_union_ms','actual_communication_union_ms','actual_expert_permutation_union_ms','actual_grouped_expert_communication_overlap_ms','actual_other_kernel_union_ms')
    for i,(x,y) in enumerate(zip(a,b)):
        match=x['actual_geometry_all_ranks']==y['actual_geometry_all_ranks']
        row=dict(ordinal=i,identity_forward_id=x['actual_forward_id'],static_forward_id=y['actual_forward_id'],actual_same_geometry=match,identity_slowest_rank=x['rank'],static_slowest_rank=y['rank'])
        for m in metrics:row.update({f'{m}_identity':x[m],f'{m}_static':y[m]})
        rows.append(row)
    write_csv(out/'paired-slowest-prefill.csv',rows)
    matching=[r for r in rows if r['actual_same_geometry']]
    summary=[]
    for m in metrics:
        values=[100*(r[f'{m}_static']/r[f'{m}_identity']-1) for r in matching if r[f'{m}_identity']>0]
        summary.append(dict(metric=m,actual_matched_steps=len(values),observed_median_change_pct=median(values) if values else None))
    write_csv(out/'summary.csv',summary)
    (out/'provenance.md').write_text('Matched chronological complete annotated prefill steps, with identical real per-rank geometry required. '
        'For each arm separately the rank with the greatest associated GPU span is selected, and all measured category unions are from that one rank. '
        'Overlapping intervals are retained; no phase maxima across different ranks are added. Actual per-request membership is not implied by matching shape. '
        'Short profiler evidence only, no full-stream service throughput comparison.\n')

def context(identity,static,out):
    """Compare matched rank geometry and retain kernel-uncovered GPU span separately."""
    def rank_steps(folder):
        groups=defaultdict(list)
        with (folder/'rank-step.csv').open() as fp:
            for row in csv.DictReader(fp):groups[int(row['actual_forward_id'])].append(row)
        return [sorted(group,key=lambda r:int(r['rank'])) for _,group in sorted(groups.items())
                if {int(r['rank']) for r in group}==set(range(8))]
    old,new=rank_steps(identity),rank_steps(static);rows=[]
    for ordinal,(a,b) in enumerate(zip(old,new)):
        same=[r['actual_step_geometry'] for r in a]==[r['actual_step_geometry'] for r in b]
        if not same:continue
        row=dict(ordinal=ordinal,actual_same_geometry=True,all_rank_two_sequence=all(r['actual_stage']=='EXTEND' and int(r['actual_batch_size'])==2 for r in a))
        for label,ranks in (('identity',a),('static',b)):
            slow=max(ranks,key=lambda r:float(r['actual_gpu_span_ms']))
            row[f'{label}_slow_rank']=int(slow['rank'])
            row[f'{label}_span_uncovered_by_assigned_kernels_ms']=float(slow['actual_gpu_span_ms'])-float(slow['actual_all_kernel_union_ms'])
            for metric in ('actual_grouped_expert_union_ms','actual_communication_union_ms','actual_all_kernel_union_ms'):
                selected=max(ranks,key=lambda r:float(r[metric]))
                row[f'{label}_max_rank_{metric}']=float(selected[metric]);row[f'{label}_max_rank_{metric}_rank']=int(selected['rank'])
        rows.append(row)
    write_csv(out/'rank-context.csv',rows)
    summaries=[]
    for scope,selected in (('all',rows),('all_rank_two_sequence',[r for r in rows if r['all_rank_two_sequence']])):
        for metric in ('span_uncovered_by_assigned_kernels_ms','max_rank_actual_grouped_expert_union_ms','max_rank_actual_communication_union_ms','max_rank_actual_all_kernel_union_ms'):
            a=[r[f'identity_{metric}'] for r in selected];b=[r[f'static_{metric}'] for r in selected]
            changes=[100*(y/x-1) for x,y in zip(a,b) if x>0]
            summaries.append(dict(scope=scope,metric=metric,actual_steps=len(selected),identity_median_ms=median(a) if a else None,
                static_median_ms=median(b) if b else None,median_paired_change_pct=median(changes) if changes else None))
    write_csv(out/'rank-context-summary.csv',summaries)
    (out/'rank-context-provenance.md').write_text('Separate rank maxima are selected for each phase; these may be different devices and are never added. '
        'The span uncovered by assigned GPU kernels is the full associated-kernel span minus the union of assigned kernels on the slowest-span rank. '
        'It can include unassigned kernels, memory operations and idle intervals; it cannot identify host wait or causal overhead by itself. '
        'The same actual per-rank geometry is required; the steady subset requires two EXTEND sequences on every rank.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=('identity','static'));a=p.parse_args()
    if a.arm:arm_report(a.root,a.arm,a.out)
    else:pair(a.root,a.out)
