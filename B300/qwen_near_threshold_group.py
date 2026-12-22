"""Recheck and combine the completed frozen short-route threshold arms."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import tempfile

if __package__:
    from . import export, run, qwen_near_threshold as near
else:
    import export, run, qwen_near_threshold as near

ARMS=('identity','0','1','2')


def read_csv(path):
    with path.open(newline='') as fp:return list(csv.DictReader(fp))


def report(root,out):
    private=root/'private';capture=run.read(private/'q235-near-capture-01/choice.json')
    manifests={};records={};summaries=[];stops=[]
    with tempfile.TemporaryDirectory() as temp:
        for arm in ARMS:
            folder=private/f'q235-near-threshold-{arm}-01';info=run.read(folder/'threshold.json')
            if any(info[k]!=v for k,v in capture.items()):raise ValueError('Measured arm differs from frozen capture choice')
            manifests[arm]=run.read(folder/'manifest.json')
            records[arm]=export.read_run(next((folder/'runs').glob('*/done.json')))
            work=Path(temp)/arm;near.report(root,arm,work)
            summary=read_csv(work/'summary.csv')[0];summaries.append(dict(arm=arm,**summary))
            if (work/'stops.csv').is_file():stops.extend(dict(arm=arm,**r) for r in read_csv(work/'stops.csv'))
    first=manifests['identity']
    if any(m['config']!=first['config'] or m['code_sha']!=first['code_sha'] or m['end']!=first['end'] for m in manifests.values()):
        raise ValueError('Threshold arms differ in actual runtime source/model/deadline')
    by_arm={r['arm']:r for r in summaries};pairs=[]
    for baseline,arm in combinations(ARMS,2):
        p=export.compare(records[arm],records[baseline]);p90=float(by_arm[arm]['p90_ttft_ms']);base_p90=float(by_arm[baseline]['p90_ttft_ms'])
        pairs.append(dict(arm=arm,baseline_arm=baseline,**p,p90_ttft_reduction_pct=100*(1-p90/base_p90)))
    out.mkdir(parents=True,exist_ok=False)
    near.write(out/'summary.csv',summaries);near.write(out/'pairs.csv',pairs)
    if stops:near.write(out/'stops.csv',stops)
    lines=[f"Frozen actual single-domain stream {capture['workload_sha256']}, {capture['requests']} requests, {capture['length']} input, one output, C{capture['concurrency']}. Runtime code {first['code_sha']}, identical {len(first['config']['sources'])} source hashes and model/config across four arms. Full client output hashes and server audits rechecked for each arm. Nearest-rank TTFT; six same-stream comparisons.",
           f"The initial Identity-layout capture observed a fully separated plan and placement in {capture['fully_separated_fraction']:.1%} of selected-setting windows and any separation in {capture['any_separated_fraction']:.1%}. The live workloads include later migrations and batching, and a distinct causal stopping-threshold effect remains unverified when the initial plans coincide. Retain all measured timing, true migration and stop-class results."]
    for r in summaries:
        lines.append(f"- {r['arm']}: {float(r['requests_per_s']):.6f} req/s; mean TTFT {float(r['mean_ttft_ms']):.6f} ms; P90 {float(r['p90_ttft_ms']):.6f} ms; {r['matching_identity']}/{r['requests']} exact original Identity outputs; {r['commits']} commits/{r['committed_pairs']} ordered pairs; budget/threshold/no-candidate stops {r['budget_stops']}/{r['threshold_stops']}/{r['no_candidate_stops']}.")
    (out/'provenance.md').write_text('\n\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root.resolve(),a.out)
