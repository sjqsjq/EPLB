"""Verify normal-service post-KV startup SUM pairs and their actual timing."""
import argparse
import math
import re
import statistics
from pathlib import Path

from qwen_extended_variant import output_agreement, variant_flags
from qwen_prover_book_report import check, engine, export, run, save, timings, timeline, verify_service
from qwen_prover_book_capacity import read_arm, KV
from qwen_route_prepare_report import PROBE
from qwen_variant_report import profile, startup

AFTER = re.compile(r'\[AERO-ROUTE-AFTER-KV\] rows=(\d+) free_before_mib=([\d.]+) free_after_mib=([\d.]+) forward=0 window=0 samples=0')


def post_kv(path, prepared):
    rows, probes = {}, {}
    kv_seen = set()
    for line in (path/'server.log').open(errors='replace'):
        rank = engine._RANK.search(line)
        if not rank:
            continue
        rank = int(rank[1])
        if KV.search(line):
            kv_seen.add(rank)
        if m:=PROBE.search(line):
            check(rank in kv_seen and rank not in probes and rank not in rows, 'Probe not uniquely after KV allocation')
            n,e,backend,group,members,first,second,verify,total=m.groups()
            check((n,e,backend,group,members)==('8','96264','nccl','world','0,1,2,3,4,5,6,7'), 'Unexpected startup SUM group or shape')
            probes[rank]=(float(first),float(second),float(verify),float(total))
        if m:=AFTER.search(line):
            check(rank in kv_seen and rank not in rows and int(m[1])==(8 if prepared else 0), 'Post-KV clock or rank mismatch')
            check((rank in probes)==prepared, 'Missing or unexpected zero SUM')
            rows[rank]=(float(m[2]),float(m[3]))
    check(set(rows)==set(range(8)) and set(probes)==(set(range(8)) if prepared else set()), 'Incomplete rank startup evidence')
    return [dict(rank=r,free_before_mib=rows[r][0],free_after_mib=rows[r][1],
                 first_host_ms=probes[r][0] if prepared else None,
                 second_host_ms=probes[r][1] if prepared else None,
                 verify_host_ms=probes[r][2] if prepared else None,
                 probe_total_host_ms=probes[r][3] if prepared else None,
                 forward=0,window=0,samples=0) for r in range(8)]


def p90(values):
    return sorted(values)[math.ceil(.9*len(values))-1]


def compare(control,prepared,out,concurrency):
    summaries, segments, startup_rows, plans = [], [], [], []
    baseline = None
    for folder, name in ((control,'control'),(prepared,'prepared')):
        info=run.read(folder/'variant.json');manifest=run.read(folder/'manifest.json')
        check(info['flags']==variant_flags('round-late-prepare-8' if name=='prepared' else 'round-late-prepare-control'), 'Flags differ from production pair')
        path=folder/'runs/prefill-prover_book-01-aero'
        record=export.read_run(path/'done.json'); row=record[0]
        verify_service(path,row,concurrency=concurrency);events=timings(path,row)
        if baseline is None:
            baseline=(record,events,info,manifest)
        else:
            base,base_events,base_info,base_manifest=baseline
            check(manifest['code_sha']==base_manifest['code_sha'] and manifest['config']==base_manifest['config'] and info['patch_sha256']==base_info['patch_sha256'], 'Not a same-source paired service')
            check(output_agreement(record,base,events,base_events)==8192,'Paired outputs differ')
        phases,_=profile(path,row['commits'],True,timeline(path,events,row))
        kv,_=read_arm(path,'aero',concurrency=concurrency)
        startup_s=startup(folder,path,False,0)[0]['start_to_measuring_s']
        startup_rows.extend(dict(arm=name,**r) for r in post_kv(path,name=='prepared'))
        first=next(r for r in (dict(zip(export.WINDOW_FIELDS,values)) for values in export.window_rows(path,row)) if r['window']==1)
        for r in phases:
            if r['window']==1:
                plans.append(dict(arm=name,rank=r['rank'],samples=first['samples'],planned_pairs=first['planned_pairs'],plan_sha256=r['plan_sha256'],layout_sha256=r['layout_sha256']))
        summaries.append(dict(arm=name,code_sha=row['code_sha'],concurrency=concurrency,requests=8192,matching_outputs=8192,
                              req_s=row['requests_per_s'],mean_ttft_ms=row['mean_ttft_ms'],p90_ttft_ms=p90([r[2] for r in events]),
                              startup_s=startup_s,kv_pool_tokens=kv['min_kv_pool_tokens'],first_window_samples=first['samples'],
                              commits=row['commits'],committed_pairs=row['committed_pairs']))
        for label,lo,hi in (('full',0,8192),('prover',0,4096),('book',4096,8192),('prover_first768',0,768),('prover_rest3328',768,4096),('book_first768',4096,4864),('book_rest3328',4864,8192)):
            e=events[lo:hi];dt=row['duration_s'] if label=='full' else max(r[1] for r in e)-min(r[0] for r in e)
            segments.append(dict(arm=name,domain=label,requests=len(e),duration_s=dt,requests_per_s=len(e)/dt,mean_ttft_ms=statistics.mean(r[2] for r in e),p90_ttft_ms=p90([r[2] for r in e])))
    out.mkdir(parents=True,exist_ok=False)
    for filename,rows in (('summary.csv',summaries),('segments.csv',segments),('startup_probe.csv',startup_rows),('first_plan.csv',plans)):
        save(out/filename,list(rows[0]),rows)
    (out/'provenance.md').write_text('Same-source normal-service startup SUM switch pair. Both arms use the same frozen 8192 ordered stream, normal migration synchronization, and identical flags except startup zero SUM. No diagnostic trace or heavy per-commit byte hashing is active; previously separately audited migration path and all actual commit plan/layout digests, exact output consistency and capacity checks remain. Per-rank logs confirm KV allocated before the optional probe and zero controller forward/window/sample clock. Startup and observed remaining device memory are separate from measured client service. First window actual samples and plan hashes are preserved; different batching may change the plan. Observed full and segment results are direct measured wall-clock values, not time-subtracted estimates.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control',type=Path);parser.add_argument('prepared',type=Path);parser.add_argument('out',type=Path)
    parser.add_argument('--concurrency',type=int,required=True)
    a=parser.parse_args();compare(a.control,a.prepared,a.out,a.concurrency)
