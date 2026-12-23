"""Actual paired DeepEP layout and AERO raw/padded count diagnostic, with no throughput claim."""
import argparse
import asyncio
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import client
import modern
import run


def patch(runtime):
    srt=runtime/'sglang/srt'
    dispatcher=srt/'layers/moe/token_dispatcher/deepep.py'
    controller=srt/'managers/pb_oeplb/modern.py'
    code=dispatcher.read_text()
    anchor='        get_global_expert_distribution_recorder().on_deepep_dispatch_normal(\n'
    if code.count(anchor)!=1:
        raise ValueError('Unexpected DeepEP normal dispatch layout hook')
    capture='''        # Diagnostic only: compare the exact sender layout and the actual receiver-aligned list.
        c = _aero._active
        capture_dir = __import__('os').environ.get('B300_DEEPEP_LAYOUT_CAPTURE')
        if c is not None and capture_dir and c._forward_started and c._seal_sample:
            from pathlib import Path
            phase_file = Path(capture_dir) / 'phase'
            if phase_file.exists():
                phase = phase_file.read_text().strip() + ('-after' if c.total_swaps else '-before')
                if not hasattr(c, '_layout_diagnostic'):
                    c._layout_diagnostic = {}
                phase_records = c._layout_diagnostic.setdefault(phase, {})
                fid = c._forward_id
                if fid in phase_records or len(phase_records) < 3:
                    layer = c.dispatch_count - 1 + c.first_moe
                    if c._should_record_this_batch and c._last_recorded_layer != layer:
                        raise RuntimeError('DeepEP layout ordinal differs from actual sampled physical layer')
                    if self.async_finish:
                        event.current_stream_wait()
                    valid_rows = int(c._sample_rows or 0) if c._should_record_this_batch else 0
                    flat = topk_ids.detach().cpu().reshape(-1).long()
                    valid = (flat >= 0) & (flat < c.num_physical_experts)
                    full = torch.bincount(flat[valid], minlength=c.num_physical_experts)
                    entry = dict(aero_raw=c._padding_work.current[layer].detach().cpu(),
                                 layout_raw=num_tokens_per_expert.detach().cpu(),
                                 dispatch_full_raw=full, receiver_aligned=list(num_recv_tokens_per_expert),
                                 actual_dispatch_rows=int(topk_ids.shape[0]), actual_valid_rows=valid_rows,
                                 actual_migrations=int(c.total_swaps), alignment=int(self._expert_alignment()))
                    phase_records.setdefault(fid, {})[layer] = entry
'''
    code=code.replace(anchor,capture+anchor)
    compile(code,str(dispatcher),'exec');dispatcher.write_text(code)
    code=controller.read_text()
    initial='    ctrl = PBOEPLBController(cfg, proxy)\n'
    if code.count(initial)!=1:
        raise ValueError('Unexpected modern initial map anchor')
    code=code.replace(initial,initial+'''    initial = ctrl._meta.physical_to_logical_map_cpu
    identity = torch.equal(initial, torch.arange(initial.shape[1], dtype=initial.dtype).expand_as(initial))
    logger.info("[AERO-LOCAL073-COUNT-INITIAL] identity=%s shape=%dx%d sha=%s", identity,
                *initial.shape, __import__('hashlib').sha256(initial.contiguous().numpy()).hexdigest())
''')
    anchor='    previous = c.total_swaps\n'
    if code.count(anchor)!=1:
        raise ValueError('Unexpected actual forward-completion hook')
    save='''    if hasattr(c, '_layout_diagnostic'):
        from pathlib import Path
        for phase, phase_records in c._layout_diagnostic.items():
            fid = c._forward_id
            if fid in phase_records and phase_records[fid]:
                path = Path(os.environ['B300_DEEPEP_LAYOUT_CAPTURE']) / f'{phase}-forward-{fid}-rank-{torch.distributed.get_rank()}.pt'
                if not path.exists():
                    torch.save(dict(phase=phase, forward=fid, rank=torch.distributed.get_rank(),
                                    layers=phase_records[fid]), path)
                phase_records[fid] = {}
'''
    code=code.replace(anchor,save+anchor)
    compile(code,str(controller),'exec');controller.write_text(code)
    return {'dispatcher':run.sha(dispatcher),'modern_hook':run.sha(controller)}


def launch(root,end):
    if end-time.time()<8100:raise RuntimeError('Startup reserve reached')
    private=(root/'private').resolve()
    source=private/'v41flash-fixed-cohort-13/prover-aero'
    if not (source/'done.json').is_file() or run.read(source/'summary.json')['reference_match_rate']!=1:
        raise ValueError('Actual native Flash13 reference missing')
    folder=private/'v41flash-deepep-layout-count-01';folder.mkdir(exist_ok=False)
    runtime=folder/'runtime';launch=run.read(source/'launch.json');cmd,flags=launch['argv'],launch['flags']
    shutil.copytree(flags['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    hashes=patch(runtime)
    data=folder/'counts';data.mkdir();flags.update(PYTHONPATH=str(runtime),B300_DEEPEP_LAYOUT_CAPTURE=str(data))
    run.write(folder/'launch.json',launch)
    run.write(folder/'manifest.json',dict(source_launch_sha256=run.sha(source/'launch.json'),patch_sha256=hashes,
              main_requests=1536,serial_requests=24,max_sampled_forwards_per_phase=3,actual_alignment=128))
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    jobs,config=client.prepare(stream)
    if config['workload_sha256']!=launch['workload_sha256']:raise ValueError('Frozen input stream differs')
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}"
    run.event(folder,'starting',trial='layout-count-diagnostic')
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),folder/'server.log')
            (data/'phase').write_text('main')
            run.event(folder,'measuring',trial='layout-count-main')
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:1536],128,1,120))
            run.write(folder/'main-requests.json',rows);run.write(folder/'main-timing.json',timing)
            (data/'phase').write_text('serial')
            run.event(folder,'measuring',trial='layout-count-serial')
            serial,serial_timing=asyncio.run(client.measure(url+'/generate',jobs[:24],1,1,120))
            run.write(folder/'serial-requests.json',serial);run.write(folder/'serial-timing.json',serial_timing)
        finally:
            run.stop(proc)
    run.event(folder,'done',trial='layout-count-diagnostic')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--until',required=True)
    a=p.parse_args();os.umask(0o077)
    def interrupted(*_):raise TimeoutError('DeepEP layout diagnostic interrupted')
    signal.signal(signal.SIGTERM,interrupted);launch(a.root,run.deadline(a.until))
