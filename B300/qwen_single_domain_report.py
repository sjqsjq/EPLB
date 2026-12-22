"""Combine verified independent C256 arms; all signs and policies are retained."""
import argparse
import csv
from pathlib import Path

from qwen_prover_book_report import check, save, run
from export import compare, read_run

METHODS=('identity','aero','static','eplb')


def report(private, results, domain, out, zero=False, calibrated=False):
    folder=private/f'q235-independent-{domain}-256-post-kv'
    names=['identity','aero','datafore','moetuner'] if calibrated else list(METHODS)+(['static0'] if zero else [])
    data={}; summaries=[]; reference_manifest=None
    for name in names:
        method='static' if name=='static0' else name
        base=folder.with_name(folder.name+'-zero') if name=='static0' else folder.with_name(folder.name+'-'+name) if calibrated and name in ('datafore','moetuner') else folder
        if calibrated:
            manifest=run.read(base/'manifest.json')
            if reference_manifest is None:reference_manifest=manifest
            else:check(manifest['config']==reference_manifest['config'] and manifest['code_sha']==reference_manifest['code_sha'],'Calibrated independent source differs')
        label=f'{folder.name}-'+name
        path=base/'runs'/f'prefill-{domain}-01-{method}'
        record=read_run(path/'done.json')
        with (results/label/'summary.csv').open() as f:
            row,=csv.DictReader(f)
        check((row['arm'],row['domain'],row['code_sha'],int(row['requests']),int(row['matching_outputs']))==
              (method,domain,record[0]['code_sha'],4096,4096),'Invalid archived independent summary')
        check(float(row['req_s'])==record[0]['requests_per_s'] and float(row['mean_ttft_ms'])==record[0]['mean_ttft_ms'],
              'Summary differs from actual run')
        check(compare(record, data.get('identity',record))['matching_requests']==4096,'Independent output agreement failed')
        data[name]=record;row['arm']=name;summaries.append(row)
    lookup={r['arm']:r for r in summaries}; pairs=[]
    for name in names:
        if name=='aero':
            continue
        a,b=lookup['aero'],lookup[name]
        pairs.append(dict(arm='aero',baseline=name,domain=domain,requests=4096,matching_requests=4096,
            throughput_change_pct=100*(float(a['req_s'])/float(b['req_s'])-1),
            mean_ttft_change_pct=100*(float(a['mean_ttft_ms'])/float(b['mean_ttft_ms'])-1),
            p90_ttft_change_pct=100*(float(a['p90_ttft_ms'])/float(b['p90_ttft_ms'])-1)))
    if zero and not calibrated:
        a,b=lookup['static0'],lookup['static']
        pairs.append(dict(arm='static0',baseline='static',domain=domain,requests=4096,matching_requests=4096,
            throughput_change_pct=100*(float(a['req_s'])/float(b['req_s'])-1),
            mean_ttft_change_pct=100*(float(a['mean_ttft_ms'])/float(b['mean_ttft_ms'])-1),
            p90_ttft_change_pct=100*(float(a['p90_ttft_ms'])/float(b['p90_ttft_ms'])-1)))
    out.mkdir(parents=True,exist_ok=False)
    save(out/'summary.csv',list(summaries[0]),summaries);save(out/'pairs.csv',list(pairs[0]),pairs)
    (out/'provenance.md').write_text(f'Independent C256 {domain} deployment, one cold service process per policy, each receiving the corresponding frozen 4096 ordered 1024/1-token requests. Verified all exact outputs against same-domain Identity and reread actual private done records. Prepared AERO post-KV SUM and live migrations or audited policy no-op, native updates, redundancy and actual KV capacities are preserved in each arm. All signed comparisons are direct client wall-clock observations. Each policy is one run. These are independent single-domain measurements.\n'+('The calibrated static controls reuse the same independently calibrated profile and proven no-replica layouts as the dual-domain controls. Actual logged KV, including any allocation differences, remains in the table.\n' if calibrated else ''))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('results',type=Path);p.add_argument('out',type=Path);p.add_argument('--domain',choices=('book','prover'),required=True);p.add_argument('--zero',action='store_true');p.add_argument('--calibrated',action='store_true')
    a=p.parse_args();report(a.private,a.results,a.domain,a.out,a.zero,a.calibrated)
