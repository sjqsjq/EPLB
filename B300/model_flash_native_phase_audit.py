"""Measure real native Flash current-stream phase intervals and receiver aligned counts."""
import argparse
import asyncio
from pathlib import Path
import os
import re
import shutil
import signal
import subprocess
import time

import numpy as np

import client
import engine
import modern
from model_formal_arm_report import evidence, write_csv
from model_flash_long_window import capacity
import run

SESSION = 'v41flash-native-phase-audit-01'


def paths(root):
    private=(root/'private').resolve()
    return private, private/'v41flash-fixed-cohort-13/prover-identity', private/SESSION


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected source anchor: {old[:65]}')
    return text.replace(old, new)


def patch(runtime):
    srt=runtime/'sglang/srt'
    hook=srt/'managers/pb_oeplb/flash_native_phase_hooks.py'
    shutil.copyfile(Path(__file__).with_name('flash_native_phase_hooks.py'), hook)
    use='from sglang.srt.managers.pb_oeplb import flash_native_phase_hooks as _phase'
    model=srt/'models/deepseek_v4.py';code=model.read_text()
    anchor='        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope\n'
    code=replace(code,anchor,anchor+'        '+use+'\n        _phase.begin(forward_batch)\n')
    anchor='        finally:\n            residual_batch.clear(forward_batch)\n'
    code=replace(code,anchor,anchor+'            _phase.end()\n')
    compile(code,str(model),'exec');model.write_text(code)
    moe=srt/'models/deepseek_v2.py';code=moe.read_text()
    anchor='        shared_output = None\n        sbo_enabled_flag = self._fuse_shared_experts_inside_sbo and not self.is_nextn\n'
    code=replace(code,anchor,'        '+use+'\n        _phase.set_layer(self.layer_id)\n'+anchor)
    compile(code,str(moe),'exec');moe.write_text(code)
    dispatcher=srt/'layers/moe/token_dispatcher/deepep.py';code=dispatcher.read_text()
    start=code.index('class _DeepEPDispatcherImplNormal(');end=code.index('class _DeepEPDispatcherImplLowLatency',start)
    normal=code[start:end]
    anchor='        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids\n'
    normal=replace(normal,anchor,anchor+'        '+use+'\n        _phase.dispatch_start(topk_ids.shape[0])\n')
    anchor='        event.current_stream_wait() if self.async_finish else ()\n\n        if isinstance(hidden_states, tuple):\n'
    normal=replace(normal,anchor,'        event.current_stream_wait() if self.async_finish else ()\n        '+use+'\n        _phase.dispatch_ready(num_recv_tokens_per_expert)\n\n        if isinstance(hidden_states, tuple):\n')
    anchor='        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM or _use_aiter or _is_npu:\n'
    normal=replace(normal,anchor,'        '+use+'\n        _phase.experts_ready()\n'+anchor)
    anchor='        self.handle = None\n        self.src2dst = None\n        return hidden_states\n'
    normal=replace(normal,anchor,'        '+use+'\n        _phase.combine_ready()\n'+anchor)
    code=code[:start]+normal+code[end:];compile(code,str(dispatcher),'exec');dispatcher.write_text(code)
    return {p.name:run.sha(p) for p in (model,moe,dispatcher,hook)}


def execute(root,end):
    private, source, folder=paths(root)
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    if not (source/'done.json').is_file():raise ValueError('Native source baseline incomplete')
    folder.mkdir(exist_ok=False);runtime=folder/'runtime';data=folder/'phases';data.mkdir()
    launch=run.read(source/'launch.json');cmd,flags=launch['argv'],launch['flags']
    if any(flags.get(k)!='0' for k in ('B300_MODERN_AERO','AERO_CANONICAL_MOE_SUM','AERO_NATIVE_RANK_REDUCE')):
        raise ValueError('Expected actual native source')
    if '--enable-eplb' in cmd or '--ep-num-redundant-experts' in cmd:
        raise ValueError('Native profiling must use no extra replicas or dynamic EPLB')
    shutil.copytree(flags['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    hashes=patch(runtime);flags.update(PYTHONPATH=str(runtime),B300_FLASH_PHASE_DIR=str(data))
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl';jobs,config=client.prepare(stream)
    if config['workload_sha256']!=launch['workload_sha256']:raise ValueError('Frozen stream differs')
    run.write(folder/'launch.json',launch);run.write(folder/'manifest.json',dict(source_launch_sha256=run.sha(source/'launch.json'),
        source_patches=hashes,actual_prefill_forward_skip=4,actual_prefill_forward_limit=12,main_requests=1024,serial_requests=24,
        concurrency=128,planned_online_migration=False))
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial='native-phase')
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),folder/'server.log')
            (data/'measure').touch();run.event(folder,'measuring',trial='native-phase')
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:1024],128,1,120))
            run.write(folder/'main-requests.json',rows);run.write(folder/'main-timing.json',timing)
            (data/'measure').unlink();rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:24],1,1,120))
            run.write(folder/'serial-requests.json',rows);run.write(folder/'serial-timing.json',timing)
        finally:
            run.stop(proc);run.write(folder/'audit.json',engine.audit(folder/'server.log','identity'))
    run.event(folder,'done',trial='native-phase')


def report(root,out,*,folder_override=None,static_sha=None):
    _,source,folder=paths(root)
    if folder_override is not None:folder=folder_override
    out.mkdir(parents=True,exist_ok=False)
    observed = run.read(folder/'main-requests.json')
    source_rows = [__import__('json').loads(line) for line in (source/'requests.jsonl').open()]
    serial=run.read(folder/'serial-requests.json')
    exact=round(1024*client.agreement(observed,source_rows[:1024])) if len(observed)==1024 else None
    serial_exact=round(24*client.agreement(serial,source_rows[:24])) if len(serial)==24 else None
    ranks,rank_ok=evidence(folder,'identity')
    audit=run.read(folder/'audit.json')
    server_args=next((line for line in (folder/'server.log').open(errors='replace') if 'server_args=' in line),'')
    if static_sha is None:
        actual_layout=bool(re.search(r"'init_expert_location': 'trivial'",server_args))
    else:
        verified={}
        for line in (folder/'server.log').open(errors='replace'):
            if match:=re.search(r'\[B300\] static map verified rank=(\d+) sha=([a-f0-9]{64})',line):verified[int(match[1])]=match[2]
        actual_layout=set(verified)==set(range(8)) and set(verified.values())=={static_sha}
    actual_native=bool(re.search(r"'enable_eplb': False",server_args)
        and re.search(r"'ep_num_redundant_experts': 0\b",server_args)
        and actual_layout
        and any('The server is fired up and ready to roll!' in line for line in (folder/'server.log').open(errors='replace'))
        and not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates')))
    same_pool=capacity(folder,'identity') is not None and capacity(folder,'identity')==capacity(source,'identity')
    rows=[]
    for rank in range(8):
        values=run.read(folder/f'phases/rank-{rank}.json')
        if len(values)!=12*40 or {(v['forward'],v['physical_layer']) for v in values}!={(f,l) for f in range(5,17) for l in range(40)}:
            raise ValueError('Missing actual phase/rank/layer data')
        for row in values:
            if row['local_experts']!=48 or row['received_aligned']%128 or any(row[k]<0 for k in ('dispatch_ms','experts_interval_ms','combine_ms')):
                raise ValueError('Unexpected actual receiver aligned geometry or time')
            rows.append(dict(rank=rank,**row))
    phases=('dispatch_ms','experts_interval_ms','combine_ms')
    forwards=[];layers=[]
    for f in range(5,17):
        actual=[r for r in rows if r['forward']==f]
        if len({tuple(r['global_tokens']) for r in actual})!=1:raise ValueError('Actual global cohort differs across ranks')
        for rank in range(8):
            values=[r for r in actual if r['rank']==rank];full=values[0]['full_forward_ms']
            sums={k:sum(r[k] for r in values) for k in phases}
            if sum(sums.values())>full*1.001:raise ValueError('Measured phase intervals overlap full forward')
            forwards.append(dict(forward=f,rank=rank,global_tokens=sum(values[0]['global_tokens']),full_forward_ms=full,
                **sums,remaining_ms=full-sum(sums.values()),expert_interval_pct=100*sums['experts_interval_ms']/full))
        for layer in range(40):
            values=[r for r in actual if r['physical_layer']==layer]
            counts=np.array([r['received_aligned'] for r in values]);times=np.array([r['experts_interval_ms'] for r in values])
            correlation=float(np.corrcoef(counts,times)[0,1]) if counts.std() and times.std() else None
            largest=counts==counts.max();slow=times==times.max()
            layers.append(dict(forward=f,physical_layer=layer,actual_max_aligned=int(counts.max()),
                actual_mean_aligned=float(counts.mean()),actual_max_experts_interval_ms=float(times.max()),
                actual_min_experts_interval_ms=float(times.min()),actual_rank_pearson=correlation,
                slowest_rank_has_largest_count=bool(np.any(largest&slow)),
                actual_max_dispatch_ms=max(r['dispatch_ms'] for r in values),actual_max_combine_ms=max(r['combine_ms'] for r in values)))
    write_csv(out/'rank-layer.csv',[dict(r,global_tokens=' '.join(map(str,r['global_tokens']))) for r in rows]);write_csv(out/'rank-forward.csv',forwards);write_csv(out/'layer-correlation.csv',layers)
    valid=exact==1024 and serial_exact==24 and rank_ok and actual_native and same_pool
    write_csv(out/'summary.csv',[dict(actual_phase_diagnostic_valid=valid,actual_main_exact=exact,actual_serial_exact=serial_exact,actual_native_config=actual_native,actual_initial_layout_verified=actual_layout,actual_same_native_capacity=same_pool,
       actual_forward_count=12,actual_rank_layer_observations=len(rows),actual_fraction_expert_interval_median_pct=float(np.median([r['expert_interval_pct'] for r in forwards])),
       actual_rank_correlation_median=float(np.median([r['actual_rank_pearson'] for r in layers if r['actual_rank_pearson'] is not None])),
       actual_highest_count_is_slowest_cells=sum(r['slowest_rank_has_largest_count'] for r in layers),actual_layer_forward_cells=len(layers),actual_online_updates=0)])
    write_csv(out/'rank-evidence.csv',ranks);run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Instrumented native Flash Prover prefix, same reference runtime and no AERO or EPLB. '
        + ('Frozen map actual eight-rank verification is required. ' if static_sha else 'Trivial initialization is verified. ') +
        'Actual 12 eager global prefill forwards after skipping the first four; all eight ranks and physical layers. '
        'CUDA events on the same current stream bracket full model forward, dispatch including its existing wait, '
        'the dispatch-ready to combine-start interval (including expert/permutation work and possible host gaps), and combine including its existing wait. '
        'One explicit event synchronization is added after the last captured forward; client timing is excluded from conclusions. '
        'These are elapsed stream intervals, not isolated kernel times or an estimate of a counterfactual service speedup. '
        'Receiver aligned counts are actual DeepEP return values. Per-layer correlations compare ranks within the same forward.\n')
    if not valid:raise ValueError('Native phase diagnostic output or zero-update gate failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('run','report','preflight'));p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--until');a=p.parse_args();os.umask(0o077)
    if a.action=='report':report(a.root,a.out)
    elif a.action=='preflight':
        import tempfile
        _,source,_=paths(a.root)
        with tempfile.TemporaryDirectory() as tmp:
            runtime=Path(tmp)/'runtime';shutil.copytree(run.read(source/'launch.json')['flags']['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'));print(patch(runtime))
    else:
        def interrupted(*_):raise TimeoutError('Flash native phase diagnostic interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,run.deadline(a.until))
