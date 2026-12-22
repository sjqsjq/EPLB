"""Freeze and benchmark new 2048/4096-token dual-domain streams without old switch input."""
import argparse
from dataclasses import replace
import fcntl
from functools import partial
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if __package__:
    from . import qwen_extended as extension, qwen_extended_arm as arm
else:
    import qwen_extended as extension, qwen_extended_arm as arm

original=extension.original
run,pb,export=extension.run,extension.pb,extension.export


def prepare(folder,model,length):
    job=replace(original.trial('identity'),input_len=length)
    dest=folder/'inputs'/job.stream
    checksum=dest.with_suffix('.sha256');metadata=dest.with_suffix('.metadata.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        if checksum.exists() or metadata.exists():
            raise FileExistsError('Incomplete frozen input preparation')
        with metadata.open('x') as f:
            subprocess.run([sys.executable,str(run.HERE/'workload.py'),'--model',str(model),
                '--scenario',pb.SCENARIO,'--count','8192','--input-len',str(length),'--output-len','1',
                '--out',str(dest)],stdout=f,check=True,timeout=900)
        checksum.write_text(run.sha(dest))
    pb.check(checksum.read_text().strip()==run.sha(dest),'Long-input file digest mismatch')
    _,spec=original.client.prepare(dest)
    pb.check((spec['scenario'],spec['count'],spec['input_len'],spec['output_len'])==(pb.SCENARIO,8192,length,1),
             'Unexpected dual-domain input shape')
    return spec['workload_sha256']


def launch(args):
    private=(args.root/'private').resolve()
    old=private/'q235-prover-book-01'
    base=run.read(private/'q235-prefill-01/manifest.json')
    end=extension.check_extension(args,base,run.read(old/'manifest.json'))
    folder=private/f'q235-prover-book-long-{args.length}'
    if folder.is_symlink() or folder.resolve().parent!=private:
        raise ValueError('Invalid long-input session')
    args.model=Path(base['config']['model']);args.model_id,args.baselines='q235','default'
    args.preflight=private/'q235.prefill.strict.json'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    folder.mkdir(exist_ok=True)
    digest=prepare(folder,args.model,args.length)
    run.event(folder,'stream_verified',input_len=args.length,workload_sha256=digest)
    if args.prepare_only:
        return
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=run.session(args,folder)
        for key,value in base['config'].items():
            if key!='sources' and value!=manifest['config'][key]:
                raise ValueError('Changed paired configuration '+key)
        identity=None;ref_events=None
        for method in pb.METHODS:
            job=replace(original.trial(method),input_len=args.length)
            path=folder/'runs'/job.key;done=path/'done.json'
            if not done.is_file():
                if path.exists():
                    raise FileExistsError('Preserve incomplete long-input arm before retry')
                if end-time.time()<8100 or (folder/'STOP').exists():
                    raise InterruptedError('Preserve closeout reserve or operator stop')
                run.event(folder,'starting',trial=job.key,input_len=args.length)
                run.run_one(args,folder,job,manifest)
            record=export.read_run(done);row=record[0]
            pb.check(row['code_sha']==manifest['code_sha'] and row['workload_sha256']==digest,'Run revision/input mismatch')
            pb.verify_service(path,row,input_len=args.length)
            events=pb.timings(path,row)
            if method=='identity':
                identity,ref_events=record,events
            pb.check(all(a[3]==b[3] for a,b in zip(events,ref_events)),'Ordered input mismatch')
            matched=export.compare(record,identity)['matching_requests']
            run.event(folder,'checked',trial=job.key,matched=matched,requests=8192,req_s=row['requests_per_s'])
            pb.check(matched==8192,'Output mismatch; preserve diagnostics')
        if not (folder/'report').exists():
            pb.report(folder,folder/'report',input_len=args.length)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True);p.add_argument('--length',type=int,choices=(2048,4096),required=True)
    p.add_argument('--port',type=int,default=31080);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--report-out',type=Path);p.add_argument('--method',choices=pb.METHODS)
    args=p.parse_args();args.root=args.root.resolve();os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.report_out:
        if args.method is None: raise ValueError('Specify completed method')
        folder=args.root/'private'/f'q235-prover-book-long-{args.length}'
        row,pair,kv,error=arm.report(folder,args.report_out,args.method,128,verify=partial(pb.verify_service,input_len=args.length))
        print(row['requests_per_s'],pair['matching_requests'])
    else:
        launch(args)
