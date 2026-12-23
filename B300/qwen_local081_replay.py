"""Run and export independent saved-tensor Qwen matched-layout and prefix replays."""
import argparse
import asyncio
from collections import defaultdict
import csv
import datetime as dt
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import re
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
COHORTS = {'prover1024':('prover',1024), 'book1024':('book',1024), 'prover4096':('prover',4096),
           'prover4096-full':('prover',4096), 'book4096':('book',4096)}
BACKGROUND_ORDERS = tuple(permutations(('near','mid','high')))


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


def mode_config(mode):
    cohort, operation = ('prover1024', mode) if mode in ('matched','prefix') else mode.rsplit('-',1)
    if cohort not in COHORTS or operation not in ('capture','matched','prefix'):
        raise ValueError('Unknown Qwen saved replay stage')
    return cohort,operation,*COHORTS[cohort]


def capture_path(private,cohort):
    return private/('q235-near-layer-matched-01' if cohort=='prover1024' else f'q235-local081-{cohort}-capture-01')


def plan_data(private,cohort='prover1024'):
    folder='q235-local081-layouts-01' if cohort=='prover1024' else f'q235-local081-{cohort}-layouts-01'
    plan = private/folder/'plans.json'
    body = plan.read_text().strip()
    return plan, hashlib.sha256(body.encode()).hexdigest(), json.loads(body)


def verify_capture_digests(capture,plans):
    for row in plans:
        combined=hashlib.sha256()
        for rank in range(8):
            file=capture/f"layer{row['layer']}-f{row['sample']}-r{rank}.pt"
            with file.open('rb') as fp:combined.update(hashlib.file_digest(fp,'sha256').digest())
        if combined.hexdigest()!=row['capture_sha']:
            raise ValueError('Saved hidden, routes, gates or reference output bytes changed')


def execute(root, mode, until):
    private, folder = paths(root,mode); folder.mkdir(exist_ok=False)
    cohort,operation,domain,tokens=mode_config(mode)
    capture = capture_path(private,cohort)
    plan,plan_sha=None,None
    if operation!='capture':
        plan,plan_sha,plans=plan_data(private,cohort)
        verify_capture_digests(capture,plans)
    target = private/'q235-local081-runtime'
    if not target.is_dir():
        raise ValueError('Prepare isolated runtime on CPU first')
    original_capture=private/'q235-near-layer-matched-01'
    if operation=='capture':
        estimated_bytes=sum(file.stat().st_size for file in original_capture.glob('layer*-r*.pt'))*tokens//1024
        if shutil.disk_usage(private).free<estimated_bytes:
            raise OSError('Insufficient disk capacity for the actual saved tensor cohort')
    previous = run.read(original_capture/'launch.json'); command = previous['argv']; flags = previous['overrides']
    # With DP attention the runtime divides this argument by dp_size.
    # Each rank must permit a complete 4096-token captured Prefill forward.
    if tokens==4096:command.extend(('--chunked-prefill-size',str(4096*int(command[command.index('--dp-size')+1]))))
    source = private/('q235-prover-book-01' if tokens==1024 else 'q235-prover-book-long-4096')
    stream = next((source/'inputs').glob('*.jsonl'))
    if run.sha(stream)!=stream.with_suffix('.sha256').read_text().strip():
        raise ValueError('Archived workload digest changed')
    jobs,spec = client.prepare(stream)
    saved_check = {} if operation=='capture' else run.read(capture/'client-check.json')
    start = next(i for i,(meta,_) in enumerate(jobs) if meta['domain']==domain)+64 if operation=='capture' else saved_check['request_start']
    selected = jobs[start:start+12]
    subset_sha = hashlib.sha256(json.dumps([[meta['index'],meta['input_sha256']] for meta,_ in selected]).encode()).hexdigest()
    if (len(selected)!=12 or len({m['input_sha256'] for m,_ in selected})!=12 or any(m['domain']!=domain or m['input_tokens']!=tokens for m,_ in selected)
            or (operation!='capture' and (spec['workload_sha256']!=saved_check['workload_sha256'] or subset_sha!=saved_check['subset_sha256']))):
        raise ValueError('Trigger inputs differ from frozen capture cohort')
    flags.update(PYTHONPATH=str(target/'python'), PYTHONDONTWRITEBYTECODE='1', B300_NEAR_LAYER_DIR=str(folder),
                 B300_NEAR_LAYERS=','.join(map(str,LAYERS)), B300_NEAR_SAMPLE_LIMIT='12',
                 B300_LOCAL081_CAPTURE=str(capture), B300_LOCAL081_MODE=operation,B300_LOCAL081_TOKENS=str(tokens))
    if plan is not None:flags.update(B300_LOCAL081_PLAN=str(plan),B300_LOCAL081_PLAN_SHA=plan_sha)
    model = Path(command[command.index('--model-path')+1]); port = command[command.index('--port')+1]
    source_files=('models/b300_near_layer_hooks.py','models/b300_near_layer_prior_hooks.py','models/qwen3_moe.py',
                  'layers/moe/token_dispatcher/deepep.py','layers/moe/ep_moe/layer.py')
    manifest = dict(mode=mode,cohort=cohort,domain=domain,input_tokens=tokens, plan_sha=plan_sha, source_capture=capture.name, subset_sha256=subset_sha,
                    captured_rank_file_digests_verified=operation!='capture',
                    requested_chunked_prefill_size=int(command[command.index('--chunked-prefill-size')+1]) if tokens==4096 else None,
                    workload_sha256=spec['workload_sha256'], source_config=run.read(original_capture/'manifest.json')['config']['index']['revision'],
                    code_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    runtime_sha256={name:run.sha(target/'python/sglang/srt'/name) for name in source_files}, repeats=REPEATS)
    run.write(folder/'manifest.json',manifest);run.write(folder/'launch.json',dict(argv=command,flags=flags))
    url=f'http://127.0.0.1:{port}';log=folder/'server.log';run.event(folder,'starting',mode=mode)
    with log.open('wb') as fp:
        proc=subprocess.Popen(command,env={**os.environ,**flags},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        run.write(folder/'pid.json',dict(pid=proc.pid,started_ns=time.time_ns()))
        try:
            run.ready(proc,url,model,log,min(until-2700,time.time()+480));(folder/'armed').touch()
            run.event(folder,'capturing' if operation=='capture' else 'replaying',mode=mode)
            rows,_=asyncio.run(client.measure(url+'/generate',selected,1,1,900,idle_timeout=900))
            with (folder/'requests.jsonl').open('w') as out:
                for row in rows:print(json.dumps(row),file=out)
            reference=source/'runs/prefill-prover_book-01-identity/requests.jsonl'
            with reference.open() as fp:
                for _ in range(start):next(fp)
                expected=[json.loads(next(fp)) for _ in selected]
            matching=sum(a.get('output_sha256')==b['output_sha256'] and a['input_sha256']==b['input_sha256'] for a,b in zip(rows,expected))
            chunk_match=re.search(r'chunked_prefill_size=(\d+)',log.read_text(errors='replace'))
            actual_chunk_size=int(chunk_match[1]) if chunk_match else None
            audit=engine.audit(log,'identity');run.write(folder/'client-check.json',dict(requests=len(rows),matching_reference=matching,request_start=start,
                                   workload_sha256=spec['workload_sha256'],subset_sha256=subset_sha,
                                   actual_chunked_prefill_size=actual_chunk_size,
                                   completed=sum('error' not in row and row.get('output_tokens')==1 for row in rows),identity_active=audit['active']))
            if len(rows)!=12 or any('error' in row or row.get('output_tokens')!=1 for row in rows) or not audit['active'] or (tokens==4096 and actual_chunk_size!=4096):
                raise ValueError('Saved replay trigger service incomplete')
        finally:
            run.stop(proc)
    run.event(folder,'done',mode=mode)


def records(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def write(path, rows):
    if rows:
        with path.open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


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


def report_capture(root,mode,out):
    private,folder=paths(root,mode);cohort,_,domain,tokens=mode_config(mode)
    checked=records(folder/'checked.jsonl')
    expected={(layer,sample) for layer in LAYERS for sample in range(12)}
    valid={(r['layer'],r['sample']) for r in checked if r.get('capture_complete') and r.get('rank_count')==8 and
           r.get('alignment')==128 and r.get('actual_forward_tokens')==tokens and r.get('routes')==tokens*8}
    file_count=sum((folder/f'layer{layer}-f{sample}-r{rank}.pt').is_file() for layer,sample in expected for rank in range(8))
    client_check=run.read(folder/'client-check.json') if (folder/'client-check.json').exists() else {}
    status=run.read(folder/'status.json') if (folder/'status.json').exists() else {}
    complete=valid==expected and len(checked)==48 and file_count==384 and client_check.get('completed')==12 and status.get('action')=='done'
    plan_ready=False;plan_sha=None
    if complete:
        planner_out=private/f'q235-local081-{cohort}-layouts-01'
        env=dict(os.environ,PYTHONPATH=str(private/'q235-local081-runtime/python'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
        try:
            result=subprocess.run(['python3','-B','-u','B300/qwen_local081_layouts.py','--capture',str(folder),'--private-out',str(planner_out),
                                   '--public-out',str(out),'--tokens',str(tokens)],env=env,check=False,timeout=1200)
            plan_ready=result.returncode==0
        except subprocess.TimeoutExpired:
            plan_ready=False
        if plan_ready:_,plan_sha,_=plan_data(private,cohort)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'capture-checks.csv',checked)
    result=dict(mode=mode,cohort=cohort,domain=domain,input_tokens=tokens,actual_capture_complete=complete,actual_rank_files=file_count,
                actual_layer_inputs=len(valid),expected_rank_files=384,expected_layer_inputs=48,plan_ready=plan_ready,plan_sha=plan_sha,
                actual_complete=complete and plan_ready,client_check=client_check,status=status)
    if tokens==4096 and client_check.get('actual_chunked_prefill_size')!=4096:
        result['reason']='Actual per-rank Prefill chunk does not permit a full 4096-token capture after DP adjustment'
    run.write(out/'summary.json',result)
    if (folder/'manifest.json').exists():shutil.copyfile(folder/'manifest.json',out/'manifest.json')
    with (out/'provenance.md').open('a') as fp:
        fp.write(f'Actual new Identity {domain} {tokens}-token cohort capture and CPU layout preparation. No timed replay in this stage. GPU replay uses these exact saved tensors.\n')
    print(json.dumps(result,indent=2),flush=True)


def report(root, mode, out):
    cohort,operation,domain,tokens=mode_config(mode)
    if operation=='capture':
        return report_capture(root,mode,out)
    private, folder = paths(root,mode)
    try:
        _, plan_sha, plans=plan_data(private,cohort)
    except FileNotFoundError:
        out.mkdir(parents=True,exist_ok=False)
        run.write(out/'summary.json',dict(mode=mode,cohort=cohort,actual_complete=False,reason='Frozen captured layout plan unavailable'))
        return
    out.mkdir(parents=True,exist_ok=False)
    measured=records(folder/'pairs.jsonl');checked=records(folder/'checked.jsonl');by_pair=defaultdict(list)
    restored={(r['layer'],r['sample']):r for r in checked if r['restored'] and r['rank_count']==8 and r['alignment']==128 and
             r['verified_weight_and_scale_bytes'] and r['verified_actual_deepep_rows'] and r['verified_frozen_logical_routes']}
    for row in measured:by_pair[row['layer'],row['sample'],row['pair']].append(row)
    pair_summary=[];expected_count=0;expected_keys=set()
    for plan in plans:
        layer,sample=plan['layer'],plan['sample'];expected=expected_pairs(plan,operation);expected_count+=len(expected)
        if operation=='matched':
            expected_order=[background for background in BACKGROUND_ORDERS[sample%6] if 'matched:'+background in expected]
            observed_order=list(dict.fromkeys(row['pair'].split(':',1)[1] for row in measured if (row['layer'],row['sample'])==(layer,sample)))
            order_ok=(observed_order==expected_order and restored.get((layer,sample),{}).get('actual_background_order')==' '.join(expected_order))
        for label, signature in expected.items():
            expected_keys.add((layer,sample,label))
            rows=by_pair[layer,sample,label]
            actual={(r['repeat'],r['order']) for r in rows}
            complete=(len(rows)==REPEATS and actual=={(i,'AB' if i%2==0 else 'BA') for i in range(REPEATS)} and
                      all((r['before_sha'],r['after_sha'],r['before_peak_rows'],r['after_peak_rows'])==signature and
                          r['capture_sha']==plan['capture_sha'] and r['rank_count']==8 and r['alignment']==128 for r in rows) and
                      (layer,sample) in restored)
            if not rows:continue
            if operation=='matched':
                complete=complete and order_ok and all(row.get('background_order')==' '.join(expected_order) and
                    row.get('background_position')==expected_order.index(label.split(':',1)[1]) for row in rows)
            result=dict(layer=layer,sample=sample,pair=label,valid_pair=complete,repeats=len(rows),before_sha=signature[0],after_sha=signature[1],
                        before_peak_rows=signature[2],after_peak_rows=signature[3],
                        median_before_wall_us=statistics.median(r['before_wall_us'] for r in rows),median_after_wall_us=statistics.median(r['after_wall_us'] for r in rows),
                        median_wall_saving_us=statistics.median(r['wall_saving_us'] for r in rows),median_cuda_saving_us=statistics.median(r['cuda_saving_us'] for r in rows),
                        positive_repeats=sum(r['wall_saving_us']>0 for r in rows),negative_repeats=sum(r['wall_saving_us']<0 for r in rows),
                        max_before_rel_l2=max(r['before_rel_l2'] for r in rows),max_after_rel_l2=max(r['after_rel_l2'] for r in rows),
                        max_before_same_layout_differing=max(r['before_same_layout_differing'] for r in rows),max_after_same_layout_differing=max(r['after_same_layout_differing'] for r in rows))
            if operation=='matched':
                result['actual_background_order']=rows[0].get('background_order')
                result['actual_background_position']=rows[0].get('background_position')
            pair_summary.append(result)
    write(out/'pair-repeats.csv',measured);write(out/'pair-summary.csv',pair_summary);write(out/'layer-checks.csv',checked)
    valid={(r['layer'],r['sample'],r['pair']):r for r in pair_summary if r['valid_pair']}
    if operation=='matched':
        matched=[];identity_peaks=[]
        for plan in plans:
            blocks=plan['blocks'];identity_peak=max(sum(blocks[i:i+16]) for i in range(0,128,16))*8/sum(blocks)
            identity_peaks.append(dict(layer=plan['layer'],sample=plan['sample'],identity_padded_peak_mean=identity_peak))
            for layout in plan['layouts']:
                row=valid.get((plan['layer'],plan['sample'],'matched:'+layout['background']))
                if row:matched.append(dict(**row,background=layout['background'],before_peak_mean=layout['before_peak_mean'],after_peak_mean=layout['after_peak_mean'],
                                           identity_padded_peak_mean=identity_peak,logical_a=layout['logical_a'],logical_b=layout['logical_b'],src_rank=layout['src_rank'],dst_rank=layout['dst_rank']))
        write(out/'matched-measurements.csv',matched)
        write(out/'identity-peaks.csv',identity_peaks)
        identity_ranges=[]
        for layer in ('all',*LAYERS):
            rows=[r for r in identity_peaks if layer=='all' or r['layer']==layer]
            identity_ranges.append(dict(layer=layer,layer_inputs=len(rows),n_requests=len({r['sample'] for r in rows}),
                min_padded_peak_mean=min(r['identity_padded_peak_mean'] for r in rows),max_padded_peak_mean=max(r['identity_padded_peak_mean'] for r in rows)))
        write(out/'identity-peak-range.csv',identity_ranges)
        counts=[]
        groups=defaultdict(set)
        for row in matched:groups[row['layer'],row['sample']].add(row['background'])
        common={key for key,group in groups.items() if group=={'near','mid','high'}}
        for scope, pool in [('all_available',matched),('common_three_backgrounds',[r for r in matched if (r['layer'],r['sample']) in common])]:
            for background in ('near','mid','high'):
                rows=[r for r in pool if r['background']==background]
                if rows:counts.append(dict(scope=scope,background=background,layer_inputs=len(rows),independent_requests=len({r['sample'] for r in rows}),mean_wall_saving_us=statistics.mean(r['median_wall_saving_us'] for r in rows),
                                           median_wall_saving_us=statistics.median(r['median_wall_saving_us'] for r in rows),
                                           positive_pairs=sum(r['median_wall_saving_us']>0 for r in rows),negative_pairs=sum(r['median_wall_saving_us']<0 for r in rows)))
        write(out/'matched-summary.csv',counts)
        contrasts=[]
        for plan in plans:
            key=plan['layer'],plan['sample'];near=valid.get((*key,'matched:near'))
            if not near:continue
            for background in ('mid','high'):
                other=valid.get((*key,'matched:'+background))
                if other:contrasts.append(dict(layer=key[0],sample=key[1],contrast=background+'_minus_near',
                    wall_difference_us=other['median_wall_saving_us']-near['median_wall_saving_us'],
                    cuda_difference_us=other['median_cuda_saving_us']-near['median_cuda_saving_us']))
        write(out/'paired-background-contrasts.csv',contrasts)
        requests=[];contrast_summary=[]
        for contrast in ('mid_minus_near','high_minus_near'):
            for sample in range(12):
                rows=[r for r in contrasts if r['contrast']==contrast and r['sample']==sample]
                if rows:requests.append(dict(sample=sample,contrast=contrast,layer_count=len(rows),all_four_layers=len(rows)==4,
                    mean_layer_wall_difference_us=statistics.mean(r['wall_difference_us'] for r in rows),
                    sum_layer_wall_difference_us=sum(r['wall_difference_us'] for r in rows),
                    mean_layer_cuda_difference_us=statistics.mean(r['cuda_difference_us'] for r in rows)))
            whole=[r for r in requests if r['contrast']==contrast and r['all_four_layers']]
            if whole:contrast_summary.append(dict(contrast=contrast,scope='request_all_four_layers',n_requests=len(whole),
                mean_wall_difference_us=statistics.mean(r['mean_layer_wall_difference_us'] for r in whole),
                median_wall_difference_us=statistics.median(r['mean_layer_wall_difference_us'] for r in whole),
                mean_cuda_difference_us=statistics.mean(r['mean_layer_cuda_difference_us'] for r in whole)))
            for layer in LAYERS:
                rows=[r for r in contrasts if r['contrast']==contrast and r['layer']==layer]
                if rows:contrast_summary.append(dict(contrast=contrast,scope=f'layer_{layer}',n_requests=len(rows),
                    mean_wall_difference_us=statistics.mean(r['wall_difference_us'] for r in rows),
                    median_wall_difference_us=statistics.median(r['wall_difference_us'] for r in rows),
                    mean_cuda_difference_us=statistics.mean(r['cuda_difference_us'] for r in rows)))
        write(out/'request-background-contrasts.csv',requests);write(out/'background-contrast-summary.csv',contrast_summary)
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
        common=[];valid_steps=defaultdict(set)
        for row in prefixes:
            if row['actual_valid']:valid_steps[row['layer'],row['sample']].add(row['step'])
        for depth in sorted({r['step'] for r in prefixes}):
            support={key for key,steps in valid_steps.items() if set(range(depth+1))<=steps}
            for step in range(depth+1):
                rows=[r for r in prefixes if r['step']==step and (r['layer'],r['sample']) in support]
                if rows:common.append(dict(common_support_depth=depth,step=step,n_layer_inputs=len(rows),n_requests=len({r['sample'] for r in rows}),mean_direct_wall_saving_us=statistics.mean(r['direct_wall_saving_us'] for r in rows),
                                           mean_incremental_wall_saving_us=statistics.mean(r['incremental_wall_saving_us'] for r in rows),
                                           mean_padded_peak_mean=statistics.mean(r['padded_peak_mean'] for r in rows),mean_headroom=statistics.mean(r['headroom'] for r in rows)))
        write(out/'prefix-common-support.csv',common)
    client_check=run.read(folder/'client-check.json') if (folder/'client-check.json').exists() else {}
    status=run.read(folder/'status.json') if (folder/'status.json').exists() else {}
    unexpected_pairs=sum(bool(value) for key,value in by_pair.items() if key not in expected_keys)
    result=dict(mode=mode,cohort=cohort,domain=domain,input_tokens=tokens,plan_sha=plan_sha,expected_pairs=expected_count,actual_pair_repetitions=len(measured),
                verified_pairs=len(valid),restored_layer_inputs=len(restored),unexpected_pair_keys=unexpected_pairs,
                actual_complete=(expected_count>0 and len(valid)==expected_count and len(restored)==len(checked)==48 and not unexpected_pairs
                                 and client_check.get('completed')==12 and client_check.get('identity_active') is True and status.get('action')=='done'),
                client_check=client_check,status=status)
    run.write(out/'summary.json',result)
    if (folder/'manifest.json').exists():shutil.copyfile(folder/'manifest.json',out/'manifest.json')
    (out/'provenance.md').write_text(f'Actual diagnostic layer replay of saved Qwen {tokens} {domain} hidden states, logical top-k IDs, gates and reference outputs. Normal DeepEP dispatch, both live FP8 projections and combine. Layout installation and all-slot weight/scale byte checks, route remap, input clones, barriers and actual padded-row checks outside timed interval. One warmup per side and ten AB/BA repetitions, max wall and CUDA event across eight ranks, old minus new. Direct prefix pairs compare Identity with each prefix; adjacent increment is measured independently, step one shares direct measurement. All signs, partial pairs and output differences retained. Diagnostic all-gather stays outside timing; production online migration has separate measurements.\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run','report'));p.add_argument('--root',type=Path,required=True)
    p.add_argument('--mode');p.add_argument('--until');p.add_argument('--out',type=Path);args=p.parse_args()
    def stop(*_):
        raise TimeoutError('Replay interrupted')
    os.umask(0o077);signal.signal(signal.SIGTERM,stop)
    if args.action=='prepare':print(prepare_runtime((args.root/'private').resolve()))
    elif args.action=='run':execute(args.root,args.mode,dt.datetime.fromisoformat(args.until.replace('Z','+00:00')).timestamp())
    else:report(args.root,args.mode,args.out)
