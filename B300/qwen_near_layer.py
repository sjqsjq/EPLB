"""Validate true EP8 fixed-input MoE replay, then export only aggregate evidence."""
import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

import numpy as np

if __package__:
    from . import client, engine, run, qwen_extended
else:
    import client, engine, run, qwen_extended

GROUPS={'first': (24,), 'rest': (28,44,71), 'matched': (24,28,44,71)}
REQUESTS={'first': (0,64,8,3), 'rest': (0,64,8,3), 'matched': (64,12,1,12)}


def service(args, root, folder, model, end):
    folder.mkdir(exist_ok=False)
    source=root/'private/q235-prover-book-01'
    stream=next((source/'inputs').glob('*.jsonl'))
    if run.sha(stream)!=stream.with_suffix('.sha256').read_text().strip():
        raise ValueError('Archived stream changed')
    jobs,spec=client.prepare(stream)
    if (spec['scenario'],spec['count'],spec['input_len'],spec['output_len'])!=('prover_book',8192,1024,1):
        raise ValueError('Unexpected actual archived workload')
    start,count,concurrency,limit=REQUESTS[args.group]
    selected=jobs[start:start+count]
    if len(selected)!=count or any(meta['phase']!=0 or meta['domain']!='prover' for meta,_ in selected):
        raise ValueError('Expected fixed Prover-only subset')
    if args.group=='matched':
        original={meta['input_sha256'] for meta,_ in jobs[:start]}
        new={meta['input_sha256'] for meta,_ in selected}
        if len(new)!=count or new & original:raise ValueError('Expected distinct subsequent Prover inputs')
    subset_hash=hashlib.sha256(json.dumps([[meta['index'],meta['input_sha256']] for meta,_ in selected]).encode()).hexdigest()
    job=run.Trial('prefill',8,8192,1024,1,concurrency,1,'prover_book','identity')
    args.model=model;args.model_id='q235';args.baselines='default'
    manifest=run.session(args,folder)
    _,cmd,env=run.command(job,model,args.port)
    env.update(B300_NEAR_LAYER_DIR=str(folder),B300_NEAR_LAYERS=','.join(map(str,GROUPS[args.group])),B300_NEAR_SAMPLE_LIMIT=str(limit))
    run.write(folder/'launch.json',dict(argv=cmd,overrides=env,code_sha=manifest['code_sha'],request_start=start,request_count=count,concurrency=concurrency,subset_sha256=subset_hash))
    log=folder/'server.log';url=f'http://127.0.0.1:{args.port}'
    run.event(folder,'starting')
    with log.open('wb') as fp:
        proc=subprocess.Popen(cmd,env={**os.environ,**env},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,model,log,min(end-2700,time.time()+420))
            (folder/'armed').touch()
            run.event(folder,'replaying',layers=GROUPS[args.group])
            rows,_=asyncio.run(client.measure(url+'/generate',selected,concurrency,1,240))
            with (folder/'requests.jsonl').open('x') as dest:
                for row in rows:print(json.dumps(row),file=dest)
            if len(rows)!=count or any('error' in r or r['output_tokens']!=1 for r in rows):
                raise ValueError('Diagnostic client incomplete')
            reference=source/'runs/prefill-prover_book-01-identity/requests.jsonl'
            with reference.open() as fp:
                for _ in range(start):next(fp)
                expected=[json.loads(next(fp)) for _ in range(count)]
            if any(a['input_sha256']!=b['input_sha256'] for a,b in zip(rows,expected)):
                raise ValueError('Diagnostic inputs differ from accepted reference')
            matching=sum(a['output_sha256']==b['output_sha256'] for a,b in zip(rows,expected))
            audit=engine.audit(log,'identity')
            if not audit['active'] or audit['commits'] or audit['eplb_updates']:
                raise ValueError('Identity service evidence failed')
            run.write(folder/'client-check.json',dict(requests=count,matching_reference=matching,workload_sha256=spec['workload_sha256'],request_start=start,concurrency=concurrency,subset_sha256=subset_hash))
        finally:run.stop(proc)
    verify(folder,args.group)
    run.event(folder,'checked',layers=GROUPS[args.group],matching_reference=matching)


def records(path):
    if path.exists():
        with path.open() as fp:return [json.loads(s) for s in fp]
    return []


def key(row):return row['layer'],row['sample']


def verify(folder,group):
    import torch
    samples=records(folder/'samples.jsonl');checked=records(folder/'checked.jsonl');pairs=records(folder/'pairs.jsonl')
    count=3
    if group=='matched':
        count=sum(row['layer']==GROUPS[group][0] for row in samples)
        if not 1<=count<=12:raise ValueError('Expected one to twelve actual new Prefill forwards')
        for index in range(count):
            if len({r['global_tokens'] for r in samples if r['sample']==index})!=1:
                raise ValueError('Layer inputs do not share the same actual forward token total')
    wanted={(layer,sample) for layer in GROUPS[group] for sample in range(count)}
    if {key(r) for r in samples}!=wanted or {key(r) for r in checked}!=wanted or len(samples)!=len(wanted) or len(checked)!=len(wanted):
        raise ValueError('Incomplete actual layer forwards or checks')
    if any(not row['restored'] or row['rank_count']!=8 or row['alignment']!=128 for row in checked):
        raise ValueError('Missing actual all-rank restore evidence')
    seen={}
    for row in samples:
        layer,sample=key(row);h=hashlib.sha256();route_count=0
        for rank in range(8):
            path=folder/f'layer{layer}-f{sample}-r{rank}.pt'
            item=torch.load(path,map_location='cpu',weights_only=True)
            if item['hidden'].shape!=item['output'].shape or item['ids'].shape!=item['gates'].shape:
                raise ValueError('Inconsistent saved input, route or output')
            route_count+=int((item['ids']>=0).sum())
            h.update(item['hidden'].contiguous().view(torch.uint8).numpy().tobytes())
        if route_count!=row['routes']:
            raise ValueError('Saved actual routes differ from all-rank planner counts')
        seen.setdefault(layer,set()).add(h.hexdigest())
        matching=[p for p in pairs if key(p)==(layer,sample)]
        if len(matching)!=row['planned_swaps']*6 or len({(p['swap'],p['repeat']) for p in matching})!=len(matching):
            raise ValueError('Incomplete interleaved pair repetitions')
        expected_pairs = {
            (swap, repeat, 'AB' if repeat % 2 == 0 else 'BA')
            for swap in range(1, row['planned_swaps'] + 1)
            for repeat in range(6)
        }
        if {(p['swap'], p['repeat'], p['order']) for p in matching} != expected_pairs:
            raise ValueError('Incorrect ordered AB/BA repetitions')
        if any(p['final_step']!=(p['swap']==row['planned_swaps']) or p['padded_peak_after']>=p['padded_peak_before'] for p in matching):
            raise ValueError('Invalid ordered layout pair')
    if any(len(v)!=count for v in seen.values()):raise ValueError('Actual distinct forwards not established')
    if group=='matched':
        for layer_id in GROUPS[group]:
            prior=folder.parent/('q235-near-layer-first-01' if layer_id==24 else 'q235-near-layer-rest-01')
            for sample in range(3):
                h=hashlib.sha256()
                for rank in range(8):
                    saved=torch.load(prior/f'layer{layer_id}-f{sample}-r{rank}.pt',map_location='cpu',weights_only=True)
                    h.update(saved['hidden'].contiguous().view(torch.uint8).numpy().tobytes())
                if h.hexdigest() in seen[layer_id]:raise ValueError('New layer-input cohort repeats a prior captured forward')
    return samples,checked,pairs


def write(path,rows):
    if rows:
        with path.open('x',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def report(folder,group,out):
    samples,checked,pairs=verify(folder,group)
    check=run.read(folder/'client-check.json');manifest=run.read(folder/'manifest.json')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'layer_samples.csv',samples);write(out/'layer_checks.csv',checked);write(out/'layer_pairs.csv',pairs)
    summary=[]
    for ident in sorted({(p['layer'],p['sample'],p['swap']) for p in pairs}):
        rows=[p for p in pairs if (p['layer'],p['sample'],p['swap'])==ident];r=rows[0]
        result={k:r[k] for k in ('layer','sample','swap','total_swaps','final_step','raw_before','raw_after','padded_before','padded_after','raw_peak_before','raw_peak_after','padded_peak_before','padded_peak_after')}
        result.update(global_tokens=next(r['global_tokens'] for r in samples if key(r)==ident[:2]),repeats=len(rows),median_before_wall_us=statistics.median(p['before_wall_us'] for p in rows),
                      median_after_wall_us=statistics.median(p['after_wall_us'] for p in rows),
                      median_wall_saving_us=statistics.median(p['wall_saving_us'] for p in rows),
                      median_cuda_saving_us=statistics.median(p['cuda_saving_us'] for p in rows),
                      max_before_differing=max(p['before_differing'] for p in rows),max_after_differing=max(p['after_differing'] for p in rows),
                      max_before_rel_l2=max(p['before_rel_l2'] for p in rows),max_after_rel_l2=max(p['after_rel_l2'] for p in rows),
                      max_before_same_layout_differing=max(p['before_same_layout_differing'] for p in rows),
                      max_after_same_layout_differing=max(p['after_same_layout_differing'] for p in rows))
        summary.append(result)
    write(out/'summary.csv',summary)
    bins=[]
    bounds=(1,1.05,1.10,1.15,1.20,1.40,1.60,1.80,float('inf'))
    for label,rs in [(f'{a:.2f}-{b:.2f}',[r for r in summary if not r['final_step'] and a<=r['padded_after']<b]) for a,b in zip(bounds,bounds[1:])]+[('final_step',[r for r in summary if r['final_step']])]:
        bins.append(dict(resulting_padded_skew=label,independent_layer_inputs=len({key(r) for r in rs}),pairs=len(rs),mean_median_wall_saving_us=statistics.mean(r['median_wall_saving_us'] for r in rs) if rs else None,
                         mean_median_cuda_saving_us=statistics.mean(r['median_cuda_saving_us'] for r in rs) if rs else None))
    write(out/'bins.csv',bins)
    (out/'provenance.md').write_text(f"Qwen3-235B-A22B-FP8, source {manifest['code_sha']}, model revision {manifest['config']['index']['revision']}. Actual Identity service EP8 DeepEP normal, both real FP8 projections and combine. {len(samples)//len(GROUPS[group])} distinct actual prefill forwards per layer {GROUPS[group]}, fixed 1024-token Prover subset starting at archived index {check.get('request_start',0)}, C{check.get('concurrency',8)}. Same frozen hidden states, selected logical experts and gate coefficients; byte-checked weight and inverse-scale swaps, old layout restored and checked on all eight ranks. Per-pair one warmup each, six AB/BA interleaved repetitions, maximum synchronized host wall and CUDA event times across eight ranks; route remap, weight transfer, clone, barrier, padding and output checks outside measured interval. Actual dispatch padded counts checked. Layer output element differences, relative L2 and repeated same-layout output differences are preserved. Diagnostic service {check['matching_reference']}/{check['requests']} tokens match accepted Identity. {len(summary)} adjacent pairs, last step excluded from regular bins and listed separately. Scope is the timed MoE-layer replay diagnostic only. Original tensors, route/gate and output data are private. Fixed subset SHA256 {check.get('subset_sha256','recorded in original private input')}.\n")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True);p.add_argument('--preflight',type=Path,required=True)
    p.add_argument('--group',choices=tuple(GROUPS),required=True);p.add_argument('--port',type=int,default=31080);p.add_argument('--report-out',type=Path)
    args=p.parse_args();os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    root=args.root.resolve();private=root/'private';old=run.read(private/'q235-prefill-01/manifest.json')
    end=qwen_extended.check_extension(args,old,run.read(private/'q235-prover-book-01/manifest.json'))
    folder=private/f'q235-near-layer-{args.group}-01'
    if args.report_out:report(folder,args.group,args.report_out)
    else:
        if end-time.time()<8100:raise ValueError('Closeout reserve')
        with (private/'.campaign.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            service(args,root,folder,Path(old['config']['model']),end)
