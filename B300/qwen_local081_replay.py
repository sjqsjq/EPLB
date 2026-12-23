"""Run and export independent saved-tensor Qwen matched-layout and prefix replays."""
import argparse
import asyncio
from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time

import client
import engine
import run

LAYERS = (24,28,44,71)
REPEATS = 10


def atomic_copy(source, target):
    temporary = target.with_suffix('.new')
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def prepare_runtime(private):
    source = private/'near-layer-v2-runtime'
    target = private/'q235-local081-runtime'
    if not target.exists():
        shutil.copytree(source, target, symlinks=True, copy_function=os.link, ignore=shutil.ignore_patterns('__pycache__'))
    models = target/'python/sglang/srt/models'
    atomic_copy(Path('B300/near_layer_hooks.py'), models/'b300_near_layer_prior_hooks.py')
    atomic_copy(Path('B300/qwen_local081_hooks.py'), models/'b300_near_layer_hooks.py')
    for name in ('b300_near_layer_prior_hooks.py','b300_near_layer_hooks.py'):
        path = models/name; compile(path.read_text(),str(path),'exec')
    return target


def paths(root, mode):
    private = (root/'private').resolve()
    return private, private/f'q235-local081-{mode}-01'


def plan_data(private):
    plan = private/'q235-local081-layouts-01/plans.json'
    body = plan.read_text().strip()
    return plan, hashlib.sha256(body.encode()).hexdigest(), json.loads(body)


def execute(root, mode, until):
    private, folder = paths(root,mode); folder.mkdir(exist_ok=False)
    capture = private/'q235-near-layer-matched-01'
    plan, plan_sha, _ = plan_data(private)
    target = private/'q235-local081-runtime'
    if not target.is_dir():
        raise ValueError('Prepare isolated runtime on CPU first')
    previous = run.read(capture/'launch.json'); command = previous['argv']; flags = previous['overrides']
    source = private/'q235-prover-book-01'
    stream = next((source/'inputs').glob('*.jsonl'))
    if run.sha(stream)!=stream.with_suffix('.sha256').read_text().strip():
        raise ValueError('Archived workload digest changed')
    jobs,spec = client.prepare(stream); saved_check = run.read(capture/'client-check.json')
    selected = jobs[saved_check['request_start']:saved_check['request_start']+saved_check['requests']]
    subset_sha = hashlib.sha256(json.dumps([[meta['index'],meta['input_sha256']] for meta,_ in selected]).encode()).hexdigest()
    if (spec['workload_sha256']!=saved_check['workload_sha256'] or subset_sha!=saved_check['subset_sha256']
            or len(selected)!=12 or any(m['domain']!='prover' or m['input_tokens']!=1024 for m,_ in selected)):
        raise ValueError('Trigger inputs differ from frozen capture cohort')
    flags.update(PYTHONPATH=str(target/'python'), PYTHONDONTWRITEBYTECODE='1', B300_NEAR_LAYER_DIR=str(folder),
                 B300_NEAR_LAYERS=','.join(map(str,LAYERS)), B300_NEAR_SAMPLE_LIMIT='12',
                 B300_LOCAL081_PLAN=str(plan), B300_LOCAL081_PLAN_SHA=plan_sha,
                 B300_LOCAL081_CAPTURE=str(capture), B300_LOCAL081_MODE=mode)
    model = Path(command[command.index('--model-path')+1]); port = command[command.index('--port')+1]
    source_files=('models/b300_near_layer_hooks.py','models/b300_near_layer_prior_hooks.py','models/qwen3_moe.py',
                  'layers/moe/token_dispatcher/deepep.py','layers/moe/ep_moe/layer.py')
    manifest = dict(mode=mode, plan_sha=plan_sha, source_capture='q235-near-layer-matched-01', subset_sha256=subset_sha,
                    workload_sha256=spec['workload_sha256'], source_config=run.read(capture/'manifest.json')['config']['index']['revision'],
                    code_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    runtime_sha256={name:run.sha(target/'python/sglang/srt'/name) for name in source_files}, repeats=REPEATS)
    run.write(folder/'manifest.json',manifest);run.write(folder/'launch.json',dict(argv=command,flags=flags))
    url=f'http://127.0.0.1:{port}';log=folder/'server.log';run.event(folder,'starting',mode=mode)
    with log.open('wb') as fp:
        proc=subprocess.Popen(command,env={**os.environ,**flags},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        run.write(folder/'pid.json',dict(pid=proc.pid,started_ns=time.time_ns()))
        try:
            run.ready(proc,url,model,log,min(until-2700,time.time()+480));(folder/'armed').touch()
            run.event(folder,'replaying',mode=mode)
            rows,_=asyncio.run(client.measure(url+'/generate',selected,1,1,900,idle_timeout=900))
            with (folder/'requests.jsonl').open('w') as out:
                for row in rows:print(json.dumps(row),file=out)
            reference=source/'runs/prefill-prover_book-01-identity/requests.jsonl'
            with reference.open() as fp:
                for _ in range(saved_check['request_start']):next(fp)
                expected=[json.loads(next(fp)) for _ in selected]
            matching=sum(a.get('output_sha256')==b['output_sha256'] and a['input_sha256']==b['input_sha256'] for a,b in zip(rows,expected))
            audit=engine.audit(log,'identity');run.write(folder/'client-check.json',dict(requests=len(rows),matching_reference=matching,
                                   completed=sum('error' not in row and row.get('output_tokens')==1 for row in rows),identity_active=audit['active']))
            if len(rows)!=12 or any('error' in row or row.get('output_tokens')!=1 for row in rows) or not audit['active']:
                raise ValueError('Saved replay trigger service incomplete')
        finally:
            run.stop(proc)
    run.event(folder,'done',mode=mode)


def records(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def write(path, rows):
    if rows:
        with path.open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def expected_pairs(plan, mode):
    if mode=='matched':
        return {'matched:'+p['background']:(p['before_sha'],p['after_sha'],p['before_peak_blocks']*128,p['after_peak_blocks']*128) for p in plan['layouts']}
    prefixes=plan['prefixes'];pairs={}
    for step in range(1,len(prefixes)):
        for typ, old in (('direct',0),('increment',step-1)):
            if typ=='increment' and step==1:continue
            a,b=prefixes[old],prefixes[step]
            pairs[f'{typ}:{step}']=(a['layout_sha'],b['layout_sha'],a['padded_peak_rows'],b['padded_peak_rows'])
    return pairs


def report(root, mode, out):
    private, folder = paths(root,mode); _, plan_sha, plans=plan_data(private)
    out.mkdir(parents=True,exist_ok=False)
    measured=records(folder/'pairs.jsonl');checked=records(folder/'checked.jsonl');by_pair=defaultdict(list)
    restored={(r['layer'],r['sample']):r for r in checked if r['restored'] and r['rank_count']==8 and r['alignment']==128 and
             r['verified_weight_and_scale_bytes'] and r['verified_actual_deepep_rows'] and r['verified_frozen_logical_routes']}
    for row in measured:by_pair[row['layer'],row['sample'],row['pair']].append(row)
    pair_summary=[];expected_count=0;expected_keys=set()
    for plan in plans:
        layer,sample=plan['layer'],plan['sample'];expected=expected_pairs(plan,mode);expected_count+=len(expected)
        for label, signature in expected.items():
            expected_keys.add((layer,sample,label))
            rows=by_pair[layer,sample,label]
            actual={(r['repeat'],r['order']) for r in rows}
            complete=(len(rows)==REPEATS and actual=={(i,'AB' if i%2==0 else 'BA') for i in range(REPEATS)} and
                      all((r['before_sha'],r['after_sha'],r['before_peak_rows'],r['after_peak_rows'])==signature and
                          r['capture_sha']==plan['capture_sha'] and r['rank_count']==8 and r['alignment']==128 for r in rows) and
                      (layer,sample) in restored)
            if not rows:continue
            result=dict(layer=layer,sample=sample,pair=label,valid_pair=complete,repeats=len(rows),before_sha=signature[0],after_sha=signature[1],
                        before_peak_rows=signature[2],after_peak_rows=signature[3],
                        median_before_wall_us=statistics.median(r['before_wall_us'] for r in rows),median_after_wall_us=statistics.median(r['after_wall_us'] for r in rows),
                        median_wall_saving_us=statistics.median(r['wall_saving_us'] for r in rows),median_cuda_saving_us=statistics.median(r['cuda_saving_us'] for r in rows),
                        positive_repeats=sum(r['wall_saving_us']>0 for r in rows),negative_repeats=sum(r['wall_saving_us']<0 for r in rows),
                        max_before_rel_l2=max(r['before_rel_l2'] for r in rows),max_after_rel_l2=max(r['after_rel_l2'] for r in rows),
                        max_before_same_layout_differing=max(r['before_same_layout_differing'] for r in rows),max_after_same_layout_differing=max(r['after_same_layout_differing'] for r in rows))
            pair_summary.append(result)
    write(out/'pair-repeats.csv',measured);write(out/'pair-summary.csv',pair_summary);write(out/'layer-checks.csv',checked)
    valid={(r['layer'],r['sample'],r['pair']):r for r in pair_summary if r['valid_pair']}
    if mode=='matched':
        matched=[]
        for plan in plans:
            for layout in plan['layouts']:
                row=valid.get((plan['layer'],plan['sample'],'matched:'+layout['background']))
                if row:matched.append(dict(**row,background=layout['background'],before_peak_mean=layout['before_peak_mean'],after_peak_mean=layout['after_peak_mean'],
                                           logical_a=layout['logical_a'],logical_b=layout['logical_b'],src_rank=layout['src_rank'],dst_rank=layout['dst_rank']))
        write(out/'matched-measurements.csv',matched)
        counts=[]
        for background in ('near','mid','high'):
            rows=[r for r in matched if r['background']==background]
            if rows:counts.append(dict(background=background,n=len(rows),mean_wall_saving_us=statistics.mean(r['median_wall_saving_us'] for r in rows),
                                       median_wall_saving_us=statistics.median(r['median_wall_saving_us'] for r in rows),
                                       positive_pairs=sum(r['median_wall_saving_us']>0 for r in rows),negative_pairs=sum(r['median_wall_saving_us']<0 for r in rows)))
        write(out/'matched-summary.csv',counts)
    else:
        prefixes=[]
        for plan in plans:
            key=plan['layer'],plan['sample']
            for step,prefix in enumerate(plan['prefixes']):
                direct=valid.get((*key,f'direct:{step}'));increment=direct if step==1 else valid.get((*key,f'increment:{step}'))
                prefixes.append(dict(layer=key[0],sample=key[1],step=step,full=step==plan['total_swaps'],budget_truncated=plan['budget_truncated'],
                    padded_peak_mean=prefix['padded_peak_mean'],headroom=prefix['headroom'],remaining_blocks=prefix['remaining_blocks'],
                    direct_wall_saving_us=0 if step==0 else direct['median_wall_saving_us'] if direct else None,
                    incremental_wall_saving_us=0 if step==0 else increment['median_wall_saving_us'] if increment else None,
                    direct_cuda_saving_us=0 if step==0 else direct['median_cuda_saving_us'] if direct else None,
                    incremental_cuda_saving_us=0 if step==0 else increment['median_cuda_saving_us'] if increment else None,
                    actual_valid=bool(key in restored and (step==0 or direct and increment))))
        write(out/'prefix-measurements.csv',prefixes);write(out/'prefix-full-by-input.csv',[r for r in prefixes if r['full']])
        common=[]
        for step in sorted({r['step'] for r in prefixes}):
            rows=[r for r in prefixes if r['step']==step and r['actual_valid']]
            if rows:common.append(dict(step=step,n=len(rows),mean_direct_wall_saving_us=statistics.mean(r['direct_wall_saving_us'] for r in rows),
                                       mean_incremental_wall_saving_us=statistics.mean(r['incremental_wall_saving_us'] for r in rows),
                                       mean_padded_peak_mean=statistics.mean(r['padded_peak_mean'] for r in rows),mean_headroom=statistics.mean(r['headroom'] for r in rows)))
        write(out/'prefix-common-support.csv',common)
    client_check=run.read(folder/'client-check.json') if (folder/'client-check.json').exists() else {}
    status=run.read(folder/'status.json') if (folder/'status.json').exists() else {}
    unexpected_pairs=sum(bool(value) for key,value in by_pair.items() if key not in expected_keys)
    result=dict(mode=mode,plan_sha=plan_sha,expected_pairs=expected_count,actual_pair_repetitions=len(measured),
                verified_pairs=len(valid),restored_layer_inputs=len(restored),unexpected_pair_keys=unexpected_pairs,
                actual_complete=(len(valid)==expected_count and len(restored)==len(checked)==48 and not unexpected_pairs
                                 and client_check.get('completed')==12 and client_check.get('identity_active') is True and status.get('action')=='done'),
                client_check=client_check,status=status)
    run.write(out/'summary.json',result)
    if (folder/'manifest.json').exists():shutil.copyfile(folder/'manifest.json',out/'manifest.json')
    (out/'provenance.md').write_text('Actual diagnostic layer replay of saved Qwen 1024 Prover hidden states, logical top-k IDs, gates and reference outputs. Normal DeepEP dispatch, both live FP8 projections and combine. Layout installation and all-slot weight/scale byte checks, route remap, input clones, barriers and actual padded-row checks outside timed interval. One warmup per side and ten AB/BA repetitions, max wall and CUDA event across eight ranks, old minus new. Direct prefix pairs compare Identity with each prefix; adjacent increment is measured independently, step one shares direct measurement. All signs, partial pairs and output differences retained. Diagnostic broadcast/all-gather is outside timing and is not production online migration.\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run','report'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode',choices=('matched','prefix'));p.add_argument('--until');p.add_argument('--out',type=Path);args=p.parse_args()
    def stop(*_):
        raise TimeoutError('Replay interrupted')
    os.umask(0o077);signal.signal(signal.SIGTERM,stop)
    if args.action=='prepare':print(prepare_runtime((args.root/'private').resolve()))
    elif args.action=='run':execute(args.root,args.mode,dt.datetime.fromisoformat(args.until.replace('Z','+00:00')).timestamp())
    else:report(args.root,args.mode,args.out)
