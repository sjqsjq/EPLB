"""Compare two accepted boundary-gated diagnostic arms with direct timings."""
import argparse
import csv
from pathlib import Path

from qwen_prover_book_report import check, save, timings, run, timeline
from qwen_variant_report import profile
from qwen_route_production_report import post_kv
from export import read_run, compare


def report(private, results, out, suffix="01"):
    raw={}; summary={}; boundaries={}; events={}; commit_profiles=[]; actual_plans=[]; client_gates=[]
    for mode in ('freeze','adapt'):
        label=f'q235-book-boundary-128-{mode}-{suffix}'
        folder=private/label; path=folder/'runs/confirm-prover_book-01-aero'
        checked=run.read(folder/'checked.json'); raw[mode]=read_run(path/'done.json')
        events[mode]=timings(path,raw[mode][0]);post_kv(path,True)
        if raw[mode][0]['commits']:
            phases,plans=profile(path,raw[mode][0]['commits'],True,timeline(path,events[mode],raw[mode][0]))
            commit_profiles.extend(dict(mode=mode,**r) for r in phases)
            actual_plans.extend(dict(mode=mode,**r) for r in plans)
        if suffix == '02':
            with (results/label/'client_gate.csv').open() as f:
                gate,=csv.DictReader(f)
            check(float(gate['prover_last_completion_s'])<=float(gate['gate_start_s'])<=float(gate['gate_ack_s'])<=float(gate['book_first_send_s']) and int(gate['rank_count'])==8 and
                  float(gate['book_first_send_s'])==min(e[0] for e in events[mode][4096:]),'Early client gate chronology differs')
            client_gates.append(gate)
        with (results/label/'summary.csv').open() as f:
            summary[mode]={r['domain']:r for r in csv.DictReader(f)}
        with (results/label/'boundary.csv').open() as f:
            boundaries[mode]={int(r['rank']):r for r in csv.DictReader(f)}
        check(set(boundaries[mode])==set(range(8)),'Incomplete boundary ranks')
        check(checked['manifest']==run.read(folder/'manifest.json')['config'],'Diagnostic manifest differs')
    check(run.read(private/f'q235-book-boundary-128-freeze-{suffix}/manifest.json')['config']==
          run.read(private/f'q235-book-boundary-128-adapt-{suffix}/manifest.json')['config'],'Different source/runtime')
    check(compare(raw['adapt'],raw['freeze'])['matching_requests']==8192,'Different ordered outputs')
    check([e[3] for e in events['freeze']]==[e[3] for e in events['adapt']],'Different ordered inputs')
    check(raw['freeze'][0]['commits']==0 and raw['adapt'][0]['commits']>0,'Incomplete freeze/adapt contrast')
    for rank in range(8):
        for key in ('weights_sha256','layout_sha256','kv_pool_tokens'):
            check(boundaries['freeze'][rank][key]==boundaries['adapt'][rank][key],'Different actual starting weights, mapping or KV')
    rows=[]; completions=[]
    for domain,lo,hi in (('full',0,8192),('prover',0,4096),('book',4096,8192)):
        a,b=summary['adapt'][domain],summary['freeze'][domain]
        for mode in ('freeze','adapt'):
            seq=events[mode][lo:hi];end=sorted(x[1] for x in seq)
            completions.append(dict(mode=mode,domain=domain,first_completion_from_first_send_ms=1000*(end[0]-min(x[0] for x in seq)),
                                    actual_first_to_last_completion_ms=1000*(end[-1]-end[0]),actual_completion_span_requests=len(seq)))
        row=dict(domain=domain,requests=hi-lo,exact_outputs=hi-lo)
        for metric in ('duration_s','req_s','mean_ttft_ms','p90_ttft_ms'):
            av,bv=float(a[metric]),float(b[metric]);row['freeze_'+metric]=bv;row['adapt_'+metric]=av;row[metric+'_change_pct']=100*(av/bv-1)
        rows.append(row)
    gate=[dict(rank=r,weight_sha256=boundaries['freeze'][r]['weights_sha256'],layout_sha256=boundaries['freeze'][r]['layout_sha256'],
               kv_pool_tokens=boundaries['freeze'][r]['kv_pool_tokens'],freeze_hash_gate_ms=boundaries['freeze'][r]['hash_gate_ms'],
               adapt_hash_gate_ms=boundaries['adapt'][r]['hash_gate_ms']) for r in range(8)]
    plan=[]
    for mode in ('freeze','adapt'):
        row=raw[mode][0]
        plan.append(dict(mode=mode,windows=row['windows'],sampled_forwards=row['sampled_forwards'],planned_pairs=row['planned_pairs'],
                         issued_plans=row['issued_plans'],commits=row['commits'],committed_pairs=row['committed_pairs'],migration_outcome=row['migration_outcome']))
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (('pairs.csv',rows),('boundary.csv',gate),('completion_spans.csv',completions),('planning.csv',plan),('profile.csv',commit_profiles),('commit_planning.csv',actual_plans)):
        save(out/name,list(table[0]),table)
    if client_gates:
        save(out/'client_gate.csv',list(client_gates[0]),client_gates)
    (out/'provenance.md').write_text('Actual C128 same-start diagnostic pair. Both arms successfully gate on the same eight-rank routed weight/scale digests, physical-to-logical placement and KV capacity, reset PaperScheduler and sampling state, and no pending migration after draining identical Prover inputs. Both use the same actual startup SUM and Book planning; the freeze arm blocks issuance, while adapt permits the original AERO transactions. Actual outputs are exactly equal for all 8192 requests. '+('Actual non-generation RPC gate is inside full-stream timing and completed before first Book submission, so Book timing is directly from measured first Book send to last completion.' if client_gates else 'Readback gate timing remains inside measured Book and full-stream durations, and is tabulated separately.')+' First-to-last completion spans are actual observed spans, with no adjusted or time-subtracted throughput. This is a deliberate boundary-controlled diagnostic, each arm one instance, so the normal-service gains and statistical variance remain separate.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('results',type=Path);p.add_argument('out',type=Path);p.add_argument('--suffix',choices=('01','02'),default='01')
    a=p.parse_args();report(a.private,a.results,a.out,a.suffix)
