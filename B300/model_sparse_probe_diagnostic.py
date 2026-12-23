"""Short real serial-probe reproduction of a failed sparse serving startup."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import client
import engine
import modern
import run
from model_formal_arm_report import evidence, write_csv
from model_sparse_handle_service import activation, paths
from patch_native_rank_reduce import skip_unused_virtual_groups


def diagnostic_folder(root,mid,domain,phase_sync,skip_virtual=False,weight_dummy=False,cycles=1,cached_dummy=False):
    private,_,single,_,_=paths(root,mid)
    session='07' if cached_dummy else '06' if cycles>1 else '05' if weight_dummy else '04' if phase_sync and skip_virtual else '03' if skip_virtual else '02' if phase_sync else '01'
    return private/f'{single.name}-{domain}-probe-diagnostic-{session}'


def instrument(runtime):
    path=runtime/'sglang/srt/layers/moe/sparse_native_reduce.py'
    code=path.read_text()
    anchor='from sglang.srt.layers.moe.native_rank_reduce import bare_combine, native_partial'
    replacement=anchor+'''\n\n\ndef phase(label):
    print(f"[SPARSE-PHASE] rank={dist.get_rank()} {label} entering synchronize",flush=True)
    torch.cuda.synchronize()
    print(f"[SPARSE-PHASE] rank={dist.get_rank()} {label} synchronized",flush=True)
'''
    if code.count(anchor)!=1:
        raise ValueError('Diagnostic source anchor differs')
    code=code.replace(anchor,replacement)
    edits={
        '    logical = logical.contiguous()':'    phase(f"entry logical={tuple(logical.shape)} local={tuple(contributions.local_ids.shape)}")\n    logical = logical.contiguous()',
        '    dummy = logical.new_zeros((logical.shape[0], 128), dtype=torch.bfloat16)':'    phase("before dummy")\n    dummy = logical.new_zeros((logical.shape[0], 128), dtype=torch.bfloat16)\n    phase("after dummy")',
        '    per_rank, per_rdma, per_expert, in_rank, _ = buffer.get_dispatch_layout(logical, world * slots)':'    per_rank, per_rdma, per_expert, in_rank, _ = buffer.get_dispatch_layout(logical, world * slots)\n    phase("dispatch layout")',
        '    return handle\n':'    phase("dummy dispatch")\n    return handle\n',
        '    row, slot = torch.where(local_ids >= 0)':'    phase("physical source keys")\n    row, slot = torch.where(local_ids >= 0)',
        '    n = original_handle[3].numel()':'    phase("moved slot exchange")\n    n = original_handle[3].numel()',
        '    if optimized:\n        partial = gather_two':'    phase("original group index")\n    if optimized:\n        partial = gather_two',
        '    result, event = bare_combine(buffer, original_handle, partial, combine_config, async_finish)':'    phase("native gather")\n    result, event = bare_combine(buffer, original_handle, partial, combine_config, async_finish)\n    phase("native combine")',
    }
    for old,new in edits.items():
        if code.count(old)!=1:
            raise ValueError(f'Diagnostic source anchor differs: {old}')
        code=code.replace(old,new)
    compile(code,str(path),'exec')
    path.write_text(code)
    dispatcher=runtime/'sglang/srt/layers/moe/token_dispatcher/deepep.py'
    code=dispatcher.read_text()
    old='                            result, event, _, _ = combine_sparse_original('
    new='                            logger.info("[SPARSE-PHASE] entering layer=%d", self._virtual_layer_id)\n'+old
    if code.count(old)!=1:
        raise ValueError('Diagnostic layer anchor differs')
    code=code.replace(old,new)
    compile(code,str(dispatcher),'exec')
    dispatcher.write_text(code)


def use_weight_dummy(package):
    """Supply initialized dummy rows without the failing new_zeros BF16 launch."""
    path=package/'srt/layers/moe/sparse_native_reduce.py'
    if path.is_symlink():
        raise ValueError('Sparse source must be isolated')
    code=path.read_text()
    old='    dummy = logical.new_zeros((logical.shape[0], 128), dtype=torch.bfloat16)'
    new='    dummy = weights[:, :1].to(torch.bfloat16).expand(-1, 128).contiguous()'
    if code.count(old)!=1:
        raise ValueError('Dummy source anchor differs')
    code=code.replace(old,new)
    compile(code,str(path),'exec')
    path.write_text(code)


def use_cached_dummy(package):
    """Initialize a per-device dummy buffer during dispatch, before expert combine."""
    moe=package/'srt/layers/moe'
    path=moe/'sparse_native_reduce.py'
    if path.is_symlink():
        raise ValueError('Sparse source must be isolated')
    code=path.read_text()
    anchor='from sglang.srt.layers.moe.native_rank_reduce import bare_combine, native_partial'
    helper='''

_dummy_buffers = {}


def prepare_cached_dummy(device, rows):
    buffer = _dummy_buffers.get(device)
    if buffer is None or buffer.shape[0] < rows:
        _dummy_buffers[device] = torch.zeros((max(16384, rows), 128), dtype=torch.bfloat16, device=device)


def get_cached_dummy(device, rows):
    buffer = _dummy_buffers[device]
    if rows > buffer.shape[0]:
        raise ValueError("Original-layout dummy was not prepared for this forward")
    return buffer[:rows]
'''
    old='    dummy = logical.new_zeros((logical.shape[0], 128), dtype=torch.bfloat16)'
    if code.count(anchor)!=1 or code.count(old)!=1:
        raise ValueError('Cached dummy source anchor differs')
    code=code.replace(anchor,anchor+helper).replace(old,'    dummy = get_cached_dummy(logical.device, logical.shape[0])')
    compile(code,str(path),'exec')
    path.write_text(code)
    dispatcher=moe/'token_dispatcher/deepep.py'
    code=dispatcher.read_text()
    old='                    self._native_logical_ids = logical_ids(topk_ids, table)'
    new=old+'''\n                    if __import__('os').getenv("AERO_SPARSE_NATIVE_HANDLE", ""):
                        from sglang.srt.layers.moe.sparse_native_reduce import prepare_cached_dummy
                        prepare_cached_dummy(topk_ids.device, topk_ids.shape[0])'''
    if code.count(old)!=1 or dispatcher.is_symlink():
        raise ValueError('Cached dummy dispatcher anchor differs')
    code=code.replace(old,new)
    compile(code,str(dispatcher),'exec')
    dispatcher.write_text(code)


def launch(root,mid,domain,end,phase_sync=False,skip_virtual=False,weight_dummy=False,cycles=1,cached_dummy=False):
    private, _, single, _, _=paths(root,mid)
    failed=single/f'{domain}-aero'
    if (failed/'done.json').exists() or not (failed/'server.log').is_file():
        raise ValueError('No failed actual sparse formal attempt to reproduce')
    if end-time.time()<8100:
        raise RuntimeError('Startup reserve reached')
    dest=diagnostic_folder(root,mid,domain,phase_sync,skip_virtual,weight_dummy,cycles,cached_dummy)
    dest.mkdir()
    previous=run.read(failed/'launch.json')
    cmd,flags=previous['argv'],previous['flags']
    runtime=dest/'runtime'
    shutil.copytree(flags['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    if phase_sync:
        instrument(runtime)
    if skip_virtual:
        skip_unused_virtual_groups(runtime/'sglang')
    if weight_dummy:
        use_weight_dummy(runtime/'sglang')
    if cached_dummy:
        use_cached_dummy(runtime/'sglang')
    flags.update(PYTHONPATH=str(runtime),CUDA_LAUNCH_BLOCKING='0' if skip_virtual and not phase_sync else '1')
    stream=private/f'{mid}-fixed-formal-input-01/{domain}-4096-1024-1.jsonl'
    jobs,config=client.prepare(stream)
    if config['workload_sha256']!=previous['workload_sha256']:
        raise ValueError('Original frozen stream differs')
    probes=[jobs[i*len(jobs)//4] for i in range(4)]
    if cycles>1:
        probes=[(dict(meta,source_index=meta['index'],index=i),body)
                for i,(meta,body) in enumerate(probes*cycles)]
    run.write(dest/'launch.json',previous)
    url=f'http://127.0.0.1:{cmd[cmd.index("--port")+1]}'
    run.event(dest,'starting',trial='serial-probes')
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            model=(root/'models'/mid).resolve()
            limit=min(end-2700,time.time()+480)
            if mid=='v3':
                run.ready(proc,url,model,dest/'server.log',limit)
            else:
                modern.ready(proc,url,model,limit,dest/'server.log')
            run.event(dest,'measuring',trial='serial-probes')
            rows,timing=asyncio.run(client.measure(url+'/generate',probes,1,1,30))
            run.write(dest/'probes.json',rows)
            run.write(dest/'timing.json',timing)
        finally:
            run.stop(proc)
            run.write(dest/'audit.json',engine.audit(dest/'server.log','aero'))
    run.event(dest,'done',trial='serial-probes')


def report(root,mid,domain,out,phase_sync=False,skip_virtual=False,weight_dummy=False,cycles=1,cached_dummy=False):
    private,_,single,_,_=paths(root,mid)
    dest=diagnostic_folder(root,mid,domain,phase_sync,skip_virtual,weight_dummy,cycles,cached_dummy)
    actual=run.read(dest/'probes.json') if (dest/'probes.json').exists() else []
    ref_file=single/f'{domain}-identity/probes_before.jsonl'
    refs={r['index']:r for r in (json.loads(line) for line in ref_file.open())}
    rows=[dict(index=r['index'],completed='error' not in r,
               exact_to_identity=r.get('output_sha256')==refs.get(r.get('source_index',r['index']),{}).get('output_sha256') and 'error' not in r)
          for r in actual]
    if cycles>1:
        for row,record in zip(rows,actual):
            row.update(source_index=record['source_index'],start_s=record['start_s'],end_s=record['end_s'])
    audit=engine.audit(dest/'server.log','aero')
    ranks,_=evidence(dest,'aero')
    active,sparse=activation(dest,'optimized')
    log=(dest/'server.log').read_text(errors='replace')
    error='CUDA invalid configuration argument' if 'CUDA error: invalid configuration argument' in log else ''
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'summary.csv',[dict(model=mid,domain=domain,expected_probes=4*cycles,actual_completed=sum(r['completed'] for r in rows),
              exact_to_identity=sum(r['exact_to_identity'] for r in rows),actual_sparse_all_ranks=active,
              actual_samples=audit['sampled_forwards'],actual_searches=audit['searches'],actual_commits=audit['commits'],
              actual_pairs=audit['committed_pairs'],error=error)])
    write_csv(out/'probe-results.csv',rows)
    write_csv(out/'rank-evidence.csv',ranks)
    write_csv(out/'sparse-layers.csv',sparse)
    # Keep stack frames only, without prompt/token contents or local absolute paths.
    frames=[]
    for line in log.splitlines():
        if 'File ' in line and '/sglang/' in line:
            frames.append(line[line.index('/sglang/')+1:])
        if 'CUDA error: invalid configuration argument' in line:
            frames.append('CUDA error: invalid configuration argument')
    if frames:
        (out/'stack.txt').write_text('\n'.join(frames)+'\n')
    if phase_sync:
        phases=[line[line.index('[SPARSE-PHASE]'):] for line in log.splitlines() if '[SPARSE-PHASE]' in line]
        (out/'phases.txt').write_text('\n'.join(phases)+'\n')
    (out/'provenance.md').write_text('Separate actual diagnostic run using the four original frozen serial probes. '
        + ('The isolated native-rank dispatcher skips unused virtual groups, retaining logical-ID bounds checks. ' if skip_virtual else
           'The isolated runtime retains the previous sparse service configuration with CUDA_LAUNCH_BLOCKING=1. ') +
        ('Explicit per-phase CUDA synchronization and layer markers localize errors. ' if phase_sync else '')+
        ('The dummy payload is initialized from an existing source route weight; only its original-layout handle is consumed. ' if weight_dummy else '')+
        ('A zero dummy buffer is initialized in dispatch before migration/combination; combine uses only a row view and the original-layout handle. ' if cached_dummy else '')+
        'This is a failure localization experiment; no formal service throughput is measured.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--model',required=True,choices=('v3','glm53','v41flash'))
    parser.add_argument('--domain',required=True,choices=('prover','book'))
    parser.add_argument('--until')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--phase-sync',action='store_true')
    parser.add_argument('--skip-virtual',action='store_true')
    parser.add_argument('--weight-dummy',action='store_true')
    parser.add_argument('--cached-dummy',action='store_true')
    parser.add_argument('--cycles',type=int,default=1)
    args=parser.parse_args()
    if not 1<=args.cycles<=8 or (args.cycles>1 and not (args.weight_dummy or args.cached_dummy)) or (args.weight_dummy and args.cached_dummy):
        parser.error('Repeated bounded probes require initialized dummy mode and at most eight cycles')
    os.umask(0o077)
    if args.action=='report':
        report(args.root,args.model,args.domain,args.out,args.phase_sync,args.skip_virtual,args.weight_dummy,args.cycles,args.cached_dummy)
    else:
        def interrupted(*_):
            raise TimeoutError('Diagnostic probe interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        launch(args.root,args.model,args.domain,run.deadline(args.until),args.phase_sync,args.skip_virtual,args.weight_dummy,args.cycles,args.cached_dummy)
