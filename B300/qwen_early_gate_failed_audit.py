"""Retain an actual early-gate measurement that failed equal-KV acceptance."""
import argparse
import math
from pathlib import Path
import statistics

from qwen_prover_book_report import check, run, engine, export, timings, timeline, save
from qwen_route_production_report import post_kv
from qwen_variant_report import profile
from qwen_prover_book_capacity import KV, PRESSURE
from qwen_freeze_book_diagnostic import GATE


def report(private,out):
    data={};rows=[];gates=[];control=[];profiles=[];plans=[]
    for mode in ('freeze','adapt'):
        folder=private/f'q235-book-boundary-128-{mode}-02';path=folder/'runs/confirm-prover_book-01-aero'
        record=export.read_run(path/'done.json');r=record[0];e=timings(path,r);post_kv(path,True)
        ack=run.read(folder/'boundary.marker.ack.json')
        check([x['rank'] for x in ack['ranks']]==list(range(8)) and all(x['ready'] and x['all_idle'] for x in ack['ranks']),'Incomplete actual client gate')
        last_prover=max(x[1] for x in e[:4096]);first_book=min(x[0] for x in e[4096:]);last_book=max(x[1] for x in e[4096:])
        check(last_prover<=ack['gate_start_s']<=ack['gate_ack_s']<=first_book,'Incorrect actual gate chronology')
        control.append(dict(mode=mode,prover_last_completion_s=last_prover,gate_start_s=ack['gate_start_s'],gate_ack_s=ack['gate_ack_s'],
                            book_first_send_s=first_book,book_last_completion_s=last_book,polls=ack['polls']))
        byrank={};kv={};pressure=[];before=0
        for line in (path/'server.log').open(errors='replace'):
            rank=engine._RANK.search(line)
            if not rank:continue
            n=int(rank[1])
            if m:=GATE.search(line):
                check(n not in byrank and m[2]==mode,'Duplicate or wrong gate record')
                byrank[n]=(m[1],m[3],float(m[4]))
            if m:=KV.search(line):kv[n]=int(m[1])
            if m:=PRESSURE.search(line):pressure.append(float(m[1]))
            if engine._ISSUE.search(line) and n not in byrank:before+=1
        check(set(kv)==set(byrank)==set(range(8)) and not before and len(set(kv.values()))==1,'Incomplete boundary or capacity log')
        actual=engine.audit(path/'server.log','aero')
        check(actual['active'] and all(actual[k]==r[k] for k in export.CHECKS+('migration_outcome',)) and r['issued_pairs']==r['committed_pairs'] and r['issued_plans']==r['commits'],'Incomplete live migration evidence')
        if r['commits']:
            ph,pl=profile(path,r['commits'],True,timeline(path,e,r));profiles.extend(ph);plans.extend(pl)
        for n in range(8):
            gates.append(dict(mode=mode,rank=n,layout_sha256=byrank[n][0],weights_sha256=byrank[n][1],hash_gate_ms=byrank[n][2],kv_tokens=kv[n],max_logged_token_usage=max(pressure)))
        data[mode]=record,e,byrank,kv,run.read(folder/'manifest.json')['config']
        for domain,cohort in (('full',e),('prover',e[:4096]),('book',e[4096:])):
            duration=r['duration_s'] if domain=='full' else max(x[1] for x in cohort)-min(x[0] for x in cohort);t=sorted(x[2] for x in cohort)
            rows.append(dict(mode=mode,domain=domain,requests=len(cohort),duration_s=duration,req_s=len(cohort)/duration,mean_ttft_ms=statistics.mean(t),p90_ttft_ms=t[math.ceil(.9*len(t))-1],commits=r['commits'],committed_pairs=r['committed_pairs'],kv_tokens=kv[0],acceptance='failed_equal_kv'))
    a,b=data['freeze'],data['adapt'];check(a[4]==b[4] and export.compare(a[0],b[0])['matching_requests']==8192 and [e[3] for e in a[1]]==[e[3] for e in b[1]],'Source or ordered outputs differ')
    check(all(a[2][i][:2]==b[2][i][:2] for i in range(8)) and a[3]!=b[3] and a[0][0]['commits']==0 and b[0][0]['commits']>0,'Expected specifically a failed equal-KV gate')
    lookup={(r['mode'],r['domain']):r for r in rows};pairs=[]
    for domain in ('full','prover','book'):
        a,b=lookup['adapt',domain],lookup['freeze',domain]
        pairs.append(dict(domain=domain,exact_outputs=a['requests'],req_s_change_pct=100*(a['req_s']/b['req_s']-1),mean_ttft_change_pct=100*(a['mean_ttft_ms']/b['mean_ttft_ms']-1),p90_ttft_change_pct=100*(a['p90_ttft_ms']/b['p90_ttft_ms']-1),acceptance='failed_equal_kv'))
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (('summary.csv',rows),('pairs.csv',pairs),('boundary.csv',gates),('client_gate.csv',control),('profile.csv',profiles),('planning.csv',plans)):
        if table:save(out/name,list(table[0]),table)
    (out/'provenance.md').write_text('Actual early pre-submission RPC diagnostic completed both streams, with 8192 exact outputs, matching same-source deployment, eight actual weight/scale and placement digests, reset scheduling state, eight all-idle RPC acknowledgements, no issued migration before the gate, and 0/3 real commits. The final acceptance gate failed: actual logged per-rank KV capacity differs by 64 tokens (freeze 990336, adapt 990272). The runner verified KV equality after the client completed, which did not prevent the mismatched trial from running. This archive preserves the observed direct Book and full durations and all signed comparisons, explicitly failed equal-KV acceptance. No repeat or strict equal-capacity mechanism claim is made. The Book interval begins at the real client submission after RPC completion, without arithmetic correction. All raw records remain private.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.private,a.out)
