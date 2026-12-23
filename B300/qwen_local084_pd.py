"""Reuse the actual Identity recorder for missing short tasks and 256-output segments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

import numpy as np
import engine
import pd_capture_legacy as pd
import run

TASKS = ('arc-e', 'arc-c', 'obqa', 'gsm8k')
CASES = (('arc-e', 64), *((task, 256) for task in TASKS))


def inputs(private):
    original = run.read(private/'q235-pd-short-01/launch.json')
    command = original['argv']
    model = Path(command[command.index('--model-path')+1])
    pd.TASKS = TASKS
    return pd.prepare(private, model, 32)


def counts(paths, prompt_tokens, count, length, *, include_first64=False):
    import torch
    expected = torch.arange(pd.EXPERTS).expand(pd.LAYERS, -1)
    total = {}
    tokens = {}
    modes = {}
    forward_ids = {}
    for path in paths:
        dump = torch.load(path, map_location='cpu', weights_only=True)
        if not torch.equal(dump['last_physical_to_logical_map'].long(), expected):
            raise ValueError('Nontrivial Identity map')
        records = dump['records']
        rank = int(records[0]['rank'])
        if rank in forward_ids or rank not in range(8):
            raise ValueError('Invalid recorder rank')
        ids = []
        for row in records:
            fid, n, mode = int(row['forward_pass_id']), int(row['capture_tokens']), row['capture_mode']
            raw = row['global_physical_count'].long()
            if row['rank'] != rank or row['gatherer_key'] != 'primary' or (ids and fid <= ids[-1]):
                raise ValueError('Invalid ordered forward record')
            ids.append(fid)
            if raw.shape != expected.shape or n < 0 or (raw < 0).any() or (raw > n).any() or not torch.all(raw.sum(1) == n*pd.TOPK):
                raise ValueError('Invalid real route counts')
            if mode == 'IDLE':
                if n:
                    raise ValueError('Idle rank has real tokens')
                continue
            if mode not in ('EXTEND', 'DECODE') or (mode == 'EXTEND' and int(row['capture_extend_tokens']) != n):
                raise ValueError('Mixed or unsupported phase')
            if not n:
                continue
            if fid in modes and modes[fid] != mode:
                raise ValueError('Mixed global forward stage')
            modes[fid] = mode
            if fid not in total:
                total[fid] = np.zeros((pd.LAYERS, pd.EXPERTS), dtype=np.int64)
                tokens[fid] = 0
            total[fid] += raw.numpy()
            tokens[fid] += n
        forward_ids[rank] = ids
    if set(forward_ids) != set(range(8)) or any(ids != forward_ids[0] for ids in forward_ids.values()):
        raise ValueError('Different global membership recording')
    prefill = sorted(fid for fid in total if modes[fid] == 'EXTEND')
    decode = sorted(fid for fid in total if modes[fid] == 'DECODE')
    if sum(tokens[fid] for fid in prefill) != prompt_tokens or len(decode) != length-1 or any(tokens[fid] != count for fid in decode):
        raise ValueError('Actual fixed batch stages or token counts differ')
    stages = {'prefill': prefill, 'decode_all': decode}
    if length == 256:
        stages.update(decode_first128=decode[:127], decode_last128=decode[127:])
        if include_first64:
            stages['decode_first64'] = decode[:63]
    matrices = {stage: sum((total[fid] for fid in fids)) for stage, fids in stages.items()}
    metadata = {stage: dict(tokens=sum(tokens[fid] for fid in fids), forwards=len(fids)) for stage, fids in stages.items()}
    return matrices, metadata


def summarize(task, length, matrices, metadata):
    from scipy.stats import spearmanr
    rows, summaries = [], []
    pairs = [('prefill', 'decode_all')]
    if length == 256:
        pairs.extend([('prefill','decode_first128'), ('prefill','decode_last128'), ('decode_first128','decode_last128')])
    for left, right in pairs:
        coeffs = []
        for layer, (x, y) in enumerate(zip(matrices[left], matrices[right])):
            rho = float(spearmanr(x, y).statistic)
            if not np.isfinite(rho):
                raise ValueError('Undefined route correlation')
            coeffs.append(rho)
            rows.append(dict(task=task, output_tokens=length, left=left, right=right, layer=layer,
                left_topk_items=int(x.sum()), right_topk_items=int(y.sum()), spearman=rho))
        summaries.append(dict(task=task, output_tokens=length, left=left, right=right,
            left_tokens=metadata[left]['tokens'], right_tokens=metadata[right]['tokens'],
            left_forwards=metadata[left]['forwards'], right_forwards=metadata[right]['forwards'],
            layers=len(coeffs), mean_spearman=float(np.mean(coeffs)), median_spearman=float(np.median(coeffs)),
            min_spearman=min(coeffs), max_spearman=max(coeffs)))
    return rows, summaries


def execute(private, until):
    root = private/'q235-local084-pd-01'
    if until-time.time() < 8100 or shutil.disk_usage(private).free < 1536*1024**2:
        raise RuntimeError('Startup or space cutoff')
    old = private/'q235-pd-short-01'
    launch = run.read(old/'launch.json')
    command, env = launch['argv'], launch['overrides']
    recorder_source = Path(env['PYTHONPATH'].split(os.pathsep)[0])/'sglang/srt/eplb/expert_distribution.py'
    manifest = run.read(old/'manifest.json')
    if run.sha(recorder_source) != manifest['recorder_sha256']:
        raise ValueError('Original recorder source differs')
    prepared = inputs(private)
    for task in ('arc-c','obqa','gsm8k'):
        if prepared[task][1]['workload_sha256'] != manifest['tasks'][task]['workload_sha256']:
            raise ValueError('Original prompt cohort changed')
    root.mkdir()
    recorder = root/'recorder'
    recorder.mkdir()
    env['SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR'] = str(recorder)
    run.write(root/'launch.json', dict(argv=command,overrides=env))
    run.write(root/'manifest.json', dict(tasks={task:meta for task,(_,meta) in prepared.items()},
        model_revision=manifest['model_revision'],recorder_sha256=manifest['recorder_sha256']))
    model = Path(command[command.index('--model-path')+1])
    port = command[command.index('--port')+1]
    url = f'http://127.0.0.1:{port}'
    http = build_opener(ProxyHandler({}))
    log = root/'server.log'
    run.event(root,'starting')
    with log.open('wb') as fp:
        proc = subprocess.Popen(command,env={**os.environ,**env},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,model,log,min(until-2700,time.time()+480))
            for task,length in CASES:
                if time.time() >= until-8100 or shutil.disk_usage(private).free < 1536*1024**2:
                    run.event(root,'paused',reason='time_or_space')
                    break
                name = f'{task}-{length}'
                dest = root/name
                dest.mkdir()
                jobs,meta = prepared[task]
                run.event(root,'capturing',trial=name,pid=proc.pid)
                run.write(dest/'input.json',jobs)
                pd.post(http,url+'/start_expert_distribution_record')
                response = pd.post(http,url+'/generate',dict(input_ids=jobs,stream=False,
                    sampling_params=dict(temperature=0,ignore_eos=True,max_new_tokens=length)),timeout=600)
                run.write(dest/'response.json',response)
                if not isinstance(response,list) or len(response)!=len(jobs):
                    raise ValueError('Incomplete actual output')
                for ids,res in zip(jobs,response):
                    m=res['meta_info']
                    if m['prompt_tokens']!=len(ids) or m['completion_tokens']!=length or m.get('cached_tokens',0) or len(res['output_ids'])!=length:
                        raise ValueError('Prompt, output or cache check failed')
                pd.post(http,url+'/stop_expert_distribution_record')
                pd.post(http,url+'/dump_expert_distribution_record')
                paths=sorted(recorder.glob('*.pt'))
                if len(paths)!=8:
                    raise ValueError('Expected all eight raw recorder files')
                paths=[Path(shutil.move(path,dest/path.name)) for path in paths]
                matrices, metadata=counts(paths,meta['prompt_tokens'],len(jobs),length)
                if not engine.audit(log,'identity')['active']:
                    raise ValueError('Identity backend unverified')
                rows,summaries=summarize(task,length,matrices,metadata)
                np.savez(dest/'counts.npz',**matrices)
                pd.write_csv(dest/'windows.csv',rows)
                pd.write_csv(dest/'summary.csv',summaries)
                run.write(dest/'done.json',dict(requests=len(jobs),output_tokens=length,rank_files=8))
                run.event(root,'task_complete',trial=name)
        finally:
            run.stop(proc)
    run.event(root,'suite_complete',completed=sum((root/f'{t}-{n}'/'done.json').exists() for t,n in CASES))


def report(private,out):
    import csv
    root=private/'q235-local084-pd-01'
    out.mkdir(parents=True,exist_ok=False)
    rows,summaries=[],[]
    for task,length in CASES:
        dest=root/f'{task}-{length}'
        if not (dest/'done.json').exists():
            continue
        for name,target in (('windows.csv',rows),('summary.csv',summaries)):
            target.extend(csv.DictReader((dest/name).open()))
    if rows:
        pd.write_csv(out/'windows.csv',rows)
        pd.write_csv(out/'summary.csv',summaries)
    (out/'provenance.md').write_text('Actual Identity EP8 same-batch route records. ARC-E 64-token missing cached task and 256-token cohorts; original three tasks use exactly their previous prompt sets. First 128 generated tokens comprise one Prefill-produced token and 127 Decode forwards; the following 128 comprise 128 Decode forwards. Both disjoint Decode blocks and whole Decode are compared with Prefill, and with each other. Actual all-rank stage token totals and 32-token batch per Decode forward required. Original inputs, raw tensors and responses remain private. Missing or failed tasks have no measured rows.\n')
    print(json.dumps(dict(completed=len({(r['task'],r['output_tokens']) for r in summaries}),correlations=len(rows))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('check','run','report'))
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--until',default='2026-12-24T03:08:21Z')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if a.action=='check':
        prepared=inputs(a.private)
        print('Verified cached task preparation',list(prepared))
    elif a.action=='run':
        execute(a.private,run.deadline(a.until))
    else:
        report(a.private,a.out)
