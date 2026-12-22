"""Combine the validated layer-24 and layers-28/44/71 communication replays."""
import argparse
import csv
from pathlib import Path
import statistics
import tempfile

if __package__:
    from . import qwen_near_layer as layer, run
else:
    import qwen_near_layer as layer, run


def read_csv(path):
    if not path.exists():return []
    with path.open(newline='') as fp:return list(csv.DictReader(fp))


def bins(rows,metric,include_final):
    bounds=(1,1.05,1.10,1.15,1.20,1.40,1.60,1.80,float('inf'))
    buckets=[(f'{low:.2f}-{high:.2f}',[r for r in rows if r['final_step']=='False' and low<=float(r[f'{metric}_after'])<high]) for low,high in zip(bounds,bounds[1:])]
    if include_final:buckets.append(('final_step',[r for r in rows if r['final_step']=='True']))
    result=[]
    for name,rs in buckets:
        wall=[float(r['median_wall_saving_us']) for r in rs];gpu=[float(r['median_cuda_saving_us']) for r in rs]
        result.append(dict(resulting_skew=name,independent_layer_inputs=len({(r['layer'],r['sample']) for r in rs}),pairs=len(rs),mean_pair_median_wall_saving_us=statistics.mean(wall) if wall else None,
                           mean_pair_median_cuda_saving_us=statistics.mean(gpu) if gpu else None,
                           positive_wall_pairs=sum(x>0 for x in wall),negative_wall_pairs=sum(x<0 for x in wall),zero_wall_pairs=sum(x==0 for x in wall)))
    if sum(r['pairs'] for r in result)!=sum(include_final or r['final_step']=='False' for r in rows):
        raise ValueError('Resulting skew bins lost or duplicated pairs')
    return result


def report(root,out):
    private=root/'private';manifests={};checks={};tables={name:[] for name in ('summary.csv','layer_samples.csv','layer_checks.csv','layer_pairs.csv')}
    with tempfile.TemporaryDirectory() as temp:
        for group in ('first','rest'):
            folder=private/f'q235-near-layer-{group}-01';manifests[group]=run.read(folder/'manifest.json');checks[group]=run.read(folder/'client-check.json')
            work=Path(temp)/group;layer.report(folder,group,work)
            for name in tables:tables[name].extend(read_csv(work/name))
    a,b=manifests.values()
    if a['code_sha']!=b['code_sha'] or a['config']!=b['config'] or a['end']!=b['end'] or checks['first']['workload_sha256']!=checks['rest']['workload_sha256']:
        raise ValueError('Layer capture groups differ in source, model or frozen input')
    rows=tables['summary.csv'];samples=tables['layer_samples.csv'];checks_table=tables['layer_checks.csv']
    if len(samples)!=12 or len(checks_table)!=12 or {int(r['layer']) for r in samples}!={24,28,44,71}:
        raise ValueError('Missing actual three-forward four-layer coverage')
    if len(tables['layer_pairs.csv'])!=6*len(rows):raise ValueError('Incomplete paired repetitions')
    out.mkdir(parents=True,exist_ok=False)
    for name,rs in tables.items():layer.write(out/name,rs)
    padded=bins(rows,'padded',True);raw=bins(rows,'raw',False)
    layer.write(out/'bins.csv',padded);layer.write(out/'raw_bins.csv',raw)
    repeats=tables['layer_pairs.csv'];final=padded[-1]
    provenance=[f"Qwen3-235B-A22B-FP8 source {a['code_sha']}, model revision {a['config']['index']['revision']}, actual EP8 DeepEP normal dispatch, two real FP8 projections and combine. Fixed actual hidden inputs, logical expert IDs, gate coefficients and byte-checked weight/inverse-scale layouts. Twelve distinct actual layer forwards across layers 24/28/44/71, three each. {len(rows)} adjacent layout pairs, {len(repeats)} interleaved paired repetitions. Per-pair timing uses maximum rank synchronized host and CUDA event durations; one warmup per layout, six AB/BA repeats. Weight installation, clones, barrier, actual dispatch count checks and output comparisons are outside timing.",
                f"Both diagnostic service request streams matched accepted original Identity at {checks['first']['matching_reference']}/{checks['first']['requests']} and {checks['rest']['matching_reference']}/{checks['rest']['requests']}. All 12 active layer samples verified actual 128-row DeepEP padding, eight ranks and original expert bytes restored. Maximum repeated-same-layout differing elements {max((max(int(r['before_same_layout_differing']),int(r['after_same_layout_differing'])) for r in repeats),default=0)}. Maximum observed relative-L2 across layouts {max((max(float(r['before_rel_l2']),float(r['after_rel_l2'])) for r in repeats),default=0):.6g}; across-layout element differences remain in the pair records.",
                f"Primary bins use resulting padded skew. Raw-skew bins are a separate supplemental view of the same non-final pairs. The last accepted exchange of each nonempty forward has its own single entry group, {final['pairs']} pairs, mean paired median host saving {final['mean_pair_median_wall_saving_us']} us, and is excluded from both regular bin sets. No timing-selected inputs or omitted negative savings. Scope is actual MoE-layer replay with communication; original layer inputs, weights and routes remain private."]
    (out/'provenance.md').write_text('\n\n'.join(provenance)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root.resolve(),a.out)
