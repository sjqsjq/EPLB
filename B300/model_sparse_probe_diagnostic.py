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


def launch(root,mid,domain,end):
    private, _, single, _, _=paths(root,mid)
    failed=single/f'{domain}-aero'
    if (failed/'done.json').exists() or not (failed/'server.log').is_file():
        raise ValueError('No failed actual sparse formal attempt to reproduce')
    if end-time.time()<8100:
        raise RuntimeError('Startup reserve reached')
    dest=private/f'{single.name}-{domain}-probe-diagnostic-01'
    dest.mkdir()
    previous=run.read(failed/'launch.json')
    cmd,flags=previous['argv'],previous['flags']
    runtime=dest/'runtime'
    shutil.copytree(flags['PYTHONPATH'],runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    flags.update(PYTHONPATH=str(runtime),CUDA_LAUNCH_BLOCKING='1')
    stream=private/f'{mid}-fixed-formal-input-01/{domain}-4096-1024-1.jsonl'
    jobs,config=client.prepare(stream)
    if config['workload_sha256']!=previous['workload_sha256']:
        raise ValueError('Original frozen stream differs')
    probes=[jobs[i*len(jobs)//4] for i in range(4)]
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


def report(root,mid,domain,out):
    private,_,single,_,_=paths(root,mid)
    dest=private/f'{single.name}-{domain}-probe-diagnostic-01'
    actual=run.read(dest/'probes.json') if (dest/'probes.json').exists() else []
    ref_file=single/f'{domain}-identity/probes_before.jsonl'
    refs={r['index']:r for r in (json.loads(line) for line in ref_file.open())}
    rows=[dict(index=r['index'],completed='error' not in r,
               exact_to_identity=r.get('output_sha256')==refs.get(r['index'],{}).get('output_sha256') and 'error' not in r)
          for r in actual]
    audit=engine.audit(dest/'server.log','aero')
    ranks,_=evidence(dest,'aero')
    active,sparse=activation(dest,'optimized')
    log=(dest/'server.log').read_text(errors='replace')
    error='CUDA invalid configuration argument' if 'CUDA error: invalid configuration argument' in log else ''
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'summary.csv',[dict(model=mid,domain=domain,expected_probes=4,actual_completed=sum(r['completed'] for r in rows),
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
    (out/'provenance.md').write_text('Separate actual diagnostic run using the four original frozen serial probes '
        'and the unchanged sparse model service configuration, CUDA_LAUNCH_BLOCKING=1, isolated runtime. '
        'This is a failure localization experiment; no formal service throughput is measured.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--model',required=True,choices=('v3','glm53','v41flash'))
    parser.add_argument('--domain',required=True,choices=('prover','book'))
    parser.add_argument('--until')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    if args.action=='report':
        report(args.root,args.model,args.domain,args.out)
    else:
        def interrupted(*_):
            raise TimeoutError('Diagnostic probe interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        launch(args.root,args.model,args.domain,run.deadline(args.until))
