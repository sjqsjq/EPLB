"""Run only the missing normal-service controls from an existing pinned checkout."""
import argparse
from dataclasses import replace
import fcntl
import os
import signal
from pathlib import Path
import sys
import time


def launch(args):
    # Import the exact experiment implementation that generated the two arms.
    sys.path.insert(0,str(args.code/'B300'))
    import qwen_extended as extension
    original,run,pb,export=extension.original,extension.run,extension.pb,extension.export
    private=(args.root/'private').resolve()
    archive=private/'q235-prover-book-01'
    ref=private/'q235-prefill-01'
    base=run.read(ref/'manifest.json')
    end=extension.check_extension(args,base,run.read(archive/'manifest.json'))
    concurrency=args.concurrency
    production=private/f'q235-prover-book-{concurrency}-ipc-round-late-prepare-control'
    paired=run.read(production/'manifest.json')
    prepared=run.read(private/f'q235-prover-book-{concurrency}-ipc-round-late-prepare-8/manifest.json')
    if any(paired[k]!=prepared[k] for k in ('code_sha','config','end')):
        raise ValueError('AERO pair deployment differs')
    args.model=Path(base['config']['model']);args.model_id='q235';args.baselines='default'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    if args.zero_replica and args.method=='identity':
        raise ValueError('Identity is already a zero-replica baseline')
    suffix='-zero' if args.zero_replica else ''
    folder=private/f'q235-prover-book-{concurrency}-post-kv-baselines{suffix}'
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder.mkdir(exist_ok=True);extension.copy_stream(archive,folder)
        manifest=run.session(args,folder)
        if manifest['code_sha']!=paired['code_sha'] or manifest['config']!=paired['config']:
            raise ValueError('Missing baseline is not from the paired source/deployment')
        reference_folder=private/('q235-prover-book-01' if concurrency==128 else f'q235-prover-book-{concurrency}')
        old=reference_folder/'runs/prefill-prover_book-01-identity'
        reference=export.read_run(old/'done.json')
        pb.verify_service(old,reference[0],concurrency=concurrency)
        job=replace(original.trial(args.method),concurrency=concurrency)
        path=folder/'runs'/job.key
        if not (path/'done.json').is_file():
            if path.exists():raise FileExistsError('Preserve incomplete baseline arm')
            if end-time.time()<8100 or (folder/'STOP').exists():raise InterruptedError('Preserve closeout reserve')
            run.event(folder,'starting',trial=job.key,concurrency=concurrency)
            command=run.command
            if args.zero_replica:
                def zero_replica_command(trial,model,port):
                    kind,argv,env=command(trial,model,port)
                    index=argv.index('--ep-num-redundant-experts')+1
                    if argv[index]!='16':raise ValueError('Unexpected original replica count')
                    argv[index]='0'
                    return kind,argv,env
                run.command=zero_replica_command
            try:
                run.run_one(args,folder,job,manifest)
            finally:
                run.command=command
        result=export.read_run(path/'done.json');row=result[0]
        if row['method']!=args.method or row['code_sha']!=manifest['code_sha'] or row['workload_sha256']!=original.REGROUPED:
            raise ValueError('Wrong baseline method, source or workload')
        pb.verify_service(path,row,concurrency=concurrency);events=pb.timings(path,row)
        if args.zero_replica:
            from qwen_dual_supplement import verify_control
            verify_control(path,args.method+'0',row)
        expected=pb.timings(old,reference[0])
        if [r[3] for r in events]!=[r[3] for r in expected] or result[1]!=reference[1]:
            raise ValueError('Baseline output or input differs from accepted reference')
        run.event(folder,'checked',trial=job.key,concurrency=concurrency,matched=8192,requests=8192,req_s=row['requests_per_s'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--preflight',type=Path,required=True);p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True);p.add_argument('--method',choices=('identity','static','eplb'),required=True)
    p.add_argument('--concurrency',type=int,choices=(64,128,256,512),default=256)
    p.add_argument('--zero-replica',action='store_true',help='Same-source static or dynamic control with zero redundant experts')
    p.add_argument('--port',type=int,default=31080);a=p.parse_args();os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_: sys.exit(143))
    launch(a)
