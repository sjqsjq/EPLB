"""Stratify actual adjacent-layout replay by realized forward size and pair within input."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import statistics
import tempfile

if __package__:
    from . import qwen_near_layer as layer, run
else:
    import qwen_near_layer as layer, run

BOUNDS=(1,1.05,1.10,1.15,1.20,1.40,1.60,1.80,float('inf'))
LABELS=tuple(f'{a:.2f}-{b:.2f}' for a,b in zip(BOUNDS,BOUNDS[1:]))


def read_csv(path):
    if not path.exists():return []
    with path.open(newline='') as fp:return list(csv.DictReader(fp))


def sample_key(row):return row['session'],row['layer'],row['sample']


def bin_index(value):
    return next(i for i,(a,b) in enumerate(zip(BOUNDS,BOUNDS[1:])) if a<=value<b)


def mean(values):return statistics.mean(values) if values else None


def report(root,out):
    private=root/'private';samples=[];pairs=[];sources={};checks={}
    with tempfile.TemporaryDirectory() as tmp:
        for group in ('first','rest','matched'):
            source=private/f'q235-near-layer-{group}-01';work=Path(tmp)/group
            layer.report(source,group,work)
            manifest=run.read(source/'manifest.json');sources[group]=manifest['code_sha'];checks[group]=run.read(source/'client-check.json')
            cohort='matched' if group=='matched' else 'original'
            ss=[dict(session=group,cohort=cohort,**r) for r in read_csv(work/'layer_samples.csv')]
            lookup={sample_key(s):s for s in ss};samples.extend(ss)
            for r in read_csv(work/'summary.csv'):
                r=dict(session=group,cohort=cohort,**r);sample=lookup[sample_key(r)]
                if 'global_tokens' in r and r['global_tokens']!=sample['global_tokens']:raise ValueError('Pair differs from actual forward size')
                r['global_tokens']=sample['global_tokens'];r['stop_reason']=sample['stop_reason'];pairs.append(r)
    if checks['matched']['request_start']!=64 or checks['matched']['concurrency']!=1 or checks['matched']['requests']!=12:
        raise ValueError('Matched service differs from fixed subsequent Prover subset')
    for r in pairs:
        r['resulting_bin']='final_step' if r['final_step']=='True' else LABELS[bin_index(float(r['padded_after']))]
    out.mkdir(parents=True,exist_ok=False)
    layer.write(out/'layer_samples.csv',samples);layer.write(out/'summary.csv',pairs)
    bins=[];cross=[];cross_samples=[];last=[]
    for cohort in ('original','matched','combined'):
        ss=[r for r in samples if cohort=='combined' or r['cohort']==cohort]
        for tokens in sorted({int(r['global_tokens']) for r in ss}):
            keys={sample_key(r) for r in ss if int(r['global_tokens'])==tokens}
            rs=[r for r in pairs if sample_key(r) in keys]
            for label in (*LABELS,'final_step'):
                subset=[r for r in rs if r['resulting_bin']==label]
                vals=[float(r['median_wall_saving_us']) for r in subset]
                bins.append(dict(cohort=cohort,actual_forward_tokens=tokens,resulting_padded_skew=label,stratum_layer_inputs=len(keys),
                    independent_layer_inputs=len({sample_key(r) for r in subset}),layout_pairs=len(subset),
                    mean_pair_median_wall_saving_us=mean(vals),mean_pair_median_cuda_saving_us=mean([float(r['median_cuda_saving_us']) for r in subset]),
                    positive_wall_pairs=sum(v>0 for v in vals),negative_wall_pairs=sum(v<0 for v in vals),zero_wall_pairs=sum(v==0 for v in vals)))
            by_input={key:[r for r in rs if sample_key(r)==key] for key in keys}
            for low,high in combinations(range(len(LABELS)),2):
                matched=[]
                for ident,ir in sorted(by_input.items()):
                    early=[r for r in ir if r['resulting_bin']==LABELS[high]]
                    near=[r for r in ir if r['resulting_bin']==LABELS[low]]
                    if not early or not near:continue
                    if max(int(r['swap']) for r in early)>=min(int(r['swap']) for r in near):raise ValueError('Padded skew bins violate chronological exchange order')
                    e=mean([float(r['median_wall_saving_us']) for r in early]);n=mean([float(r['median_wall_saving_us']) for r in near]);eg=mean([float(r['median_cuda_saving_us']) for r in early]);ng=mean([float(r['median_cuda_saving_us']) for r in near])
                    item=dict(cohort=cohort,actual_forward_tokens=tokens,session=ident[0],layer=ident[1],sample=ident[2],early_resulting_skew=LABELS[high],near_resulting_skew=LABELS[low],early_layout_pairs=len(early),near_layout_pairs=len(near),early_wall_saving_us=e,near_wall_saving_us=n,early_minus_near_wall_us=e-n,early_minus_near_cuda_us=eg-ng)
                    matched.append(item);cross_samples.append(item)
                cross.append(dict(cohort=cohort,actual_forward_tokens=tokens,early_resulting_skew=LABELS[high],near_resulting_skew=LABELS[low],paired_layer_inputs=len(matched),early_layout_pairs=sum(r['early_layout_pairs'] for r in matched),near_layout_pairs=sum(r['near_layout_pairs'] for r in matched),mean_paired_early_minus_near_wall_us=mean([r['early_minus_near_wall_us'] for r in matched]),mean_paired_early_minus_near_cuda_us=mean([r['early_minus_near_cuda_us'] for r in matched])))
            for ident,ir in sorted(by_input.items()):
                final=[r for r in ir if r['resulting_bin']=='final_step'];earlier=[r for r in ir if r['resulting_bin']!='final_step']
                if final and earlier:
                    if len(final)!=1:raise ValueError('Final step duplicated')
                    last.append(dict(cohort=cohort,actual_forward_tokens=tokens,session=ident[0],layer=ident[1],sample=ident[2],earlier_layout_pairs=len(earlier),final_layout_pairs=1,earlier_mean_wall_saving_us=mean([float(r['median_wall_saving_us']) for r in earlier]),final_wall_saving_us=float(final[0]['median_wall_saving_us'])))
    layer.write(out/'stratified_bins.csv',bins);layer.write(out/'cross_bins.csv',cross);layer.write(out/'cross_bin_inputs.csv',cross_samples);layer.write(out/'final_pairs.csv',last)
    matched_samples=[s for s in samples if s['cohort']=='matched'];matched_pairs=[s for s in pairs if s['cohort']=='matched']
    (out/'provenance.md').write_text(f"Original first/rest sources {sources['first']}/{sources['rest']}, new matched source {sources['matched']}. New capture uses frozen single Prover subset indices 64–75, C1, one output, fixed sequential selection and at most twelve actual Prefill forwards. Captured layer inputs are checked distinct from previous actual inputs. Actual forward token totals stratify bins; both original and matched cohorts are retained separately and combined transparently by exact total. {len(matched_samples)} new layer inputs, {len(matched_pairs)} new adjacent layouts and six AB/BA repetitions per pair. Native layer timing, weights/FP8 scales, routes and gate coefficients are checked as in the original replay. Per pair the six paired differences are aggregated by median before binning. Each cohort/token/bin reports independent layer inputs and layout pairs, including empty boxes and all signed savings. Cross-bin comparison averages pair medians within each same layer/input and compares higher resulting padded skew earlier exchanges with lower resulting skew later exchanges, counting each independent paired input once per crossed bin. Final accepted exchange is excluded from regular and cross-bin groups; supplemental final_pairs compares its saving against earlier exchanges within that same input. All actual planner stop reasons retained. This is fixed-input MoE-layer diagnostic scope. New diagnostic service agreement {checks['matched']['matching_reference']}/{checks['matched']['requests']} with same-input accepted original Identity. No timing-selected prompts or repeated best-only bins.\n")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root.resolve(),a.out)
