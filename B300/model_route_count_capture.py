"""Capture actual Flash sampled physical router IDs privately for a CUDA counter comparison."""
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


def launch(root,end):
    if end-time.time()<8100:
        raise RuntimeError('Startup reserve reached')
    private=(root/'private').resolve()
    source=private/'v41flash-fixed-formal-13-prover-collect-01/collect'
    if not (source/'done.json').is_file():
        raise ValueError('Actual collection reference must be complete')
    folder=private/'v41flash-route-count-capture-01'
    folder.mkdir()
    runtime=folder/'runtime'
    previous=run.read(source/'launch.json')
    cmd,flags=previous['argv'],previous['flags']
    shutil.copytree(flags['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    controller=runtime/'sglang/srt/managers/pb_oeplb/controller.py'
    code=controller.read_text()
    anchor='        flat = topk_ids.reshape(-1)'
    if code.count(anchor)!=1:
        raise ValueError('Actual route recorder anchor differs')
    code=code.replace(anchor,'''        if __import__('os').path.isfile(__import__('os').environ.get('B300_ROUTE_COUNT_CAPTURE', '') + '/armed'):
            if not hasattr(self, '_count_capture_forwards'):
                self._count_capture_forwards = {}
            fid = self._forward_id
            if fid in self._count_capture_forwards or len(self._count_capture_forwards) < 3:
                rec = self._count_capture_forwards.setdefault(fid, {})
                rec[layer_id] = topk_ids.detach().cpu()
'''+anchor)
    end_anchor='    def _finish_route_sample(self):\n'
    if code.count(end_anchor)!=1:
        raise ValueError('Actual sample finish anchor differs')
    code=code.replace(end_anchor,end_anchor+'''        captures = getattr(self, '_count_capture_forwards', {})
        if self._forward_id in captures and captures[self._forward_id]:
            from pathlib import Path
            dest = Path(__import__('os').environ['B300_ROUTE_COUNT_CAPTURE'])
            path = dest / f'forward-{self._forward_id}-rank-{torch.distributed.get_rank()}.pt'
            if not path.exists():
                torch.save({'rank': torch.distributed.get_rank(), 'forward': self._forward_id,
                            'rows': self._sample_token_count, 'layers': captures[self._forward_id]}, path)
            captures[self._forward_id] = {}
''')
    compile(code,str(controller),'exec')
    controller.write_text(code)
    data=folder/'ids';data.mkdir()
    flags.update(PYTHONPATH=str(runtime),B300_ROUTE_COUNT_CAPTURE=str(data))
    run.write(folder/'launch.json',previous)
    stream=private/'v41flash-fixed-formal-input-01/prover-4096-1024-1.jsonl'
    jobs,config=client.prepare(stream)
    if config['workload_sha256']!=previous['workload_sha256']:
        raise ValueError('Frozen input stream differs')
    run.write(folder/'manifest.json',dict(workload_sha256=config['workload_sha256'],source_launch_sha256=run.sha(source/'launch.json'),
              capture_controller_sha256=run.sha(controller),actual_requested=384,max_sampled_forwards=3))
    run.event(folder,'starting',trial='route-capture')
    url=f'http://127.0.0.1:{cmd[cmd.index("--port")+1]}'
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            modern.ready(proc,url,(root/'models/v41flash').resolve(),min(end-2700,time.time()+480),folder/'server.log')
            (data/'armed').touch()
            run.event(folder,'measuring',trial='route-capture')
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs[:384],128,1,60))
            run.write(folder/'requests.json',rows)
            run.write(folder/'timing.json',timing)
        finally:
            run.stop(proc)
    run.event(folder,'done',trial='route-capture')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--until',required=True)
    args=parser.parse_args()
    os.umask(0o077)
    def interrupted(*_):
        raise TimeoutError('Route ID capture interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    launch(args.root,run.deadline(args.until))
