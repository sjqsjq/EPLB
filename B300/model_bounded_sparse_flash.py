"""Actual bounded, half-sampled Flash policy with the exact sparse count variant."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import signal
import time

import engine
import run
import model_sparse_handle_service as service
from model_formal_arm_report import write_csv
from model_native_budget_flash import cap_evidence, effective_budget
from model_native_sampling_flash import active_sampling, sampling_rows


def configure(mid='v41flash'):
    if mid=='v41flash':
        service.CASES[mid]=('08','16','v41flash-rank-exact-cohort-runtime-08','15','book')
    else:
        service.CASES[mid]=('03','08','glm53-rank-exact-cohort-runtime-03','07','prover')


def prepare(root,ordinary,extreme,mid='v41flash'):
    private,original,folder,_,full=service.paths(root,mid)
    bounded=private/'v41flash-fixed-cohort-13'
    if not run.read(full/'gate.json')['passed'] or not run.read(bounded/'gate.json')['passed']:
        raise ValueError('Missing actual fixed sparse or bounded-policy proof')
    for domain in ('prover','book'):
        path=full/f'{domain}-aero'
        summary=run.read(path/'summary.json')
        active,_=service.activation(path,'optimized')
        if not (path/'done.json').is_file() or summary.get('completed')!=4096 or not active:
            raise ValueError('Full sparse source lacks actual single-domain service evidence')
        if mid=='v41flash' and summary['reference_match_rate']!=1:
            raise ValueError('Flash full sparse source lacks exact single-domain online evidence')
    with ordinary.open() as fp:
        uniform=list(csv.DictReader(fp))
    with extreme.open() as fp:
        idle=list(csv.DictReader(fp))
    if len(uniform)!=8 or len(idle)!=9 or any(row['timed']!='True' or int(row['optimized_counts_native_mismatches'])
              or int(row['timed_output_mismatches']) for row in uniform+idle):
        raise ValueError('Count variant CUDA proof incomplete')
    if any(float(row['optimized_counts_median_max_rank_gpu_ms'])>=float(row['optimized_handle_median_max_rank_gpu_ms'])
           for row in uniform+idle if row['scenario']=='sparse'):
        raise ValueError('Sparse count exchange did not improve representative shapes')
    if len([r for r in idle if r['scenario']=='no_moved_route' and int(r['moved_slots'])==0])!=3:
        raise ValueError('Missing global empty moved-payload proof')
    config=run.read(original/'cohorts.json')
    service.reference_controls(original,config)
    folder.mkdir(exist_ok=False)
    run.write(folder/'cohorts.json',config)
    files={}
    for runtime in ('fixed-runtime','formal-runtime'):
        target=folder/runtime
        shutil.copytree(full/runtime,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
        package='sglang/srt/managers/pb_oeplb'
        paths=[]
        for name in ('config.py','modern.py','controller.py','paper_scheduler.py'):
            rel=f'{package}/{name}'
            if (target/rel).is_symlink():
                raise ValueError('Controller must remain isolated')
            if mid=='glm53' and name=='modern.py':
                code=(target/rel).read_text()
                old='max_total_ops=1 if diagnostic else 300, min_swap_ops=1 if diagnostic else 8)'
                if code.count(old)!=1:
                    raise ValueError('GLM actual full-policy configuration anchor differs')
                code=code.replace(old,'max_total_ops=32, min_swap_ops=8, sample_interval=2, regular_window=32, recovery_window=16)')
                compile(code,str(target/rel),'exec')
                (target/rel).write_text(code)
            else:
                shutil.copyfile(bounded/runtime/rel,target/rel)
            paths.append(rel)
        moe=target/'sglang/srt/layers/moe'
        dispatcher=moe/'token_dispatcher/deepep.py'
        code=dispatcher.read_text()
        code=code.replace('sparse_mode not in ("optimized", "rebuilt")','sparse_mode not in ("optimized", "rebuilt", "optimized_counts")')
        old='optimized=sparse_mode == "optimized")'
        if code.count(old)!=1:
            raise ValueError('Sparse dispatcher source differs')
        code=code.replace(old,'optimized=sparse_mode != "rebuilt", count_optimized=sparse_mode == "optimized_counts")')
        compile(code,str(dispatcher),'exec')
        dispatcher.write_text(code)
        paths.append('sglang/srt/layers/moe/token_dispatcher/deepep.py')
        for name in ('sparse_native_reduce.py','sparse_exchange.py'):
            shutil.copyfile(run.HERE/name,moe/name)
            paths.append(f'sglang/srt/layers/moe/{name}')
        files[runtime]={name:run.sha(target/name) for name in paths}
    manifest=run.read(full/'manifest.json')
    manifest.update(mode='optimized_counts',formal_reference=full.name,policy_reference=bounded.name,
                    budget=32,layer_cap=8,track_sample_interval=2,regular_window=32,recovery_window=16,
                    count_proof_sha256=run.sha(ordinary),extreme_count_proof_sha256=run.sha(extreme),
                    patched_runtime_sha256=files)
    run.write(folder/'manifest.json',manifest)


def policy(path):
    windows=cap_evidence(path)
    valid=effective_budget(path) and active_sampling(path,'13') and bool(windows) and all(r['within_cap'] for r in windows)
    for line in (path/'server.log').open(errors='replace'):
        if (match:=engine._COMMIT.search(line)) and int(match[1])>32:
            valid=False
    write_csv(path/'bounded-policy-windows.csv',windows)
    write_csv(path/'sampling-startup.csv',sampling_rows(path))
    run.write(path/'bounded-policy-gate.json',dict(passed=valid))
    return valid


def report(root,domain,out,mid='v41flash'):
    _,_,folder,_,_=service.paths(root,mid)
    if domain is None:
        service.report_fixed(root,mid,out)
        path=folder/'aero'
    else:
        service.report_formal(root,mid,domain,'aero',out)
        path=folder/f'{domain}-aero'
    for name in ('bounded-policy-gate.json','bounded-policy-windows.csv','sampling-startup.csv'):
        if (path/name).is_file():
            shutil.copyfile(path/name,out/name)
    if domain and (path/'bounded-policy-gate.json').exists() and not run.read(path/'bounded-policy-gate.json')['passed']:
        with (out/'summary.csv').open() as fp:
            rows=list(csv.DictReader(fp))
        for row in rows:
            row.update(scope='diagnostic',validated_requests_per_s='')
        write_csv(out/'summary.csv',rows)
    with (out/'provenance.md').open('a') as fp:
        fp.write('Independent bounded sparse count variant combines the measured Flash13 stride2/32-16 '
                 'policy (32 pair budget, 8 layers) with verified original-handle arithmetic and count '
                 'exchange. Expected effective policy startup on all eight ranks, actual layer caps '
                 'and transaction sizes are required in addition to exact output and sparse gates. '
                 'The full original sparse arm is a separate prior reference, not the same policy.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','fixed','formal','report-fixed','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--model',choices=('v41flash','glm53'),default='v41flash')
    parser.add_argument('--ordinary',type=Path)
    parser.add_argument('--extreme',type=Path)
    parser.add_argument('--domain',choices=('prover','book'))
    parser.add_argument('--until')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    configure(args.model)
    _,_,folder,_,_=service.paths(args.root,args.model)
    if args.action=='prepare':
        prepare(args.root,args.ordinary,args.extreme,args.model)
    elif args.action in ('report-fixed','report'):
        report(args.root,args.domain if args.action=='report' else None,args.out,args.model)
    else:
        def interrupted(*_):
            raise TimeoutError('Bounded sparse arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        end=run.deadline(args.until)
        if end-time.time()<8100:
            raise RuntimeError('Startup reserve reached')
        path=folder/('aero' if args.action=='fixed' else f'{args.domain}-aero')
        try:
            if args.action=='fixed':
                service.fixed(args.root,args.model,end)
            else:
                service.formal(args.root,args.model,args.domain,end)
        finally:
            if (path/'server.log').is_file():
                passed=policy(path)
                if args.action=='fixed' and (folder/'gate.json').is_file():
                    gate=run.read(folder/'gate.json')
                    gate.update(passed=gate['passed'] and passed,bounded_policy_verified=passed)
                    run.write(folder/'gate.json',gate)
        if not run.read(path/'bounded-policy-gate.json')['passed']:
            raise RuntimeError('Actual bounded sparse policy gate failed')
