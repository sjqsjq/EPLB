"""Run one isolated, explicitly configured IPC variant against the frozen dual-domain workload."""
import argparse
from dataclasses import replace
import fcntl
import os
import signal
import sys
from pathlib import Path
import time

if __package__:
    from . import qwen_extended as extension
else:
    import qwen_extended as extension

original = extension.original
run, pb, export = extension.run, extension.pb, extension.export
FLAGS = {'off': ('0','0','0','0','0','0'), 'indices': ('1','0','0','0','0','0'),
         'reuse': ('1','1','0','0','0','0'), 'audit': ('1','1','1','0','0','0'),
         'round': ('1','1','0','1','0','0'), 'event': ('1','1','0','1','1','0'),
         'event-audit': ('1','1','1','1','1','0'),
         'prebuild': ('1','1','0','1','0','1'), 'prebuild-audit': ('1','1','1','1','0','1'),
         'round-trace': ('1','1','0','1','0','0'), 'round-window-trace': ('1','1','0','1','0','0'),
         'round-window-prepare-control': ('1','1','1','1','0','0'),
         'round-window-prepare-8': ('1','1','1','1','0','0'),
         'round-late-prepare-control': ('1','1','0','1','0','0'),
         'round-late-prepare-8': ('1','1','0','1','0','0')}


def variant_flags(name):
    values=FLAGS[name]
    flags = dict(zip(('AERO_PREPARE_INDICES','AERO_REUSE_IPC','AERO_VERIFY_MIGRATION_BYTES',
                     'AERO_IPC_CACHE_ROUND','AERO_FORWARD_EVENT','AERO_PREBUILD_IPC'),values),
                AERO_PROFILE_MIGRATION='1')
    if name in ('round-trace','round-window-trace','round-window-prepare-control','round-window-prepare-8'):
        flags['AERO_FIRST_WAVE_TRACE'] = '1'
    if name in ('round-window-trace','round-window-prepare-control','round-window-prepare-8'):
        flags['AERO_WINDOW_PHASE_TRACE'] = '1'
    if name in ('round-window-prepare-control','round-window-prepare-8'):
        flags['AERO_ROUTE_REDUCE_PREPARE_ROWS'] = '8' if name.endswith('-8') else '0'
    if name in ('round-late-prepare-control','round-late-prepare-8'):
        flags.update(AERO_FIRST_WAVE_TRACE='0', AERO_WINDOW_PHASE_TRACE='0',
                     AERO_LATE_ROUTE_PREPARE_ROWS='8' if name.endswith('-8') else '0')
    return flags


def output_agreement(record, control, events, reference):
    row, base = record[0], control[0]
    pb.check(all(row[k] == base[k] for k in export.GROUP if k != 'code_sha'),
             'Variant differs from reference deployment or workload')
    pb.check(len(events)==len(reference)==8192 and all(a[3]==b[3] for a,b in zip(events,reference)),
             'Variant differs in ordered input')
    return sum(a==b for a,b in zip(record[1],control[1]))


def audit_bytes(path, commits):
    counts={rank:[0,0] for rank in range(8)}
    with (path/'server.log').open(errors='replace') as logfile:
        for line in logfile:
            rank=pb.engine._RANK.search(line)
            if rank:
                counts[int(rank[1])][0]+=int('IPC byte audit passed' in line)
                counts[int(rank[1])][1]+=int('published mapping audit passed' in line)
    pb.check(commits>0 and all(value==[commits,commits] for value in counts.values()),
             'Missing all-rank per-commit byte and mapping audit evidence')


def launch(args):
    private=(args.root/'private').resolve()
    old=private/'q235-prover-book-01'
    base=run.read(private/'q235-prefill-01/manifest.json')
    end=extension.check_extension(args,base,run.read(old/'manifest.json'))
    folder=private/f'q235-prover-book-{args.concurrency}-ipc-{args.variant}'
    reference=old if args.concurrency==128 else private/f'q235-prover-book-{args.concurrency}'
    identity=reference/'runs/prefill-prover_book-01-identity'
    control=export.read_run(identity/'done.json')
    pb.verify_service(identity,control[0],concurrency=args.concurrency)
    reference_events=pb.timings(identity,control[0])
    args.model=Path(base['config']['model'])
    args.model_id,args.baselines='q235','default'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    flags=variant_flags(args.variant)
    os.environ.update(flags)
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if folder.is_symlink() or folder.resolve().parent!=private:
            raise ValueError('Invalid isolated variant directory')
        folder.mkdir(exist_ok=True)
        extension.copy_stream(old,folder)
        description=dict(flags=flags,concurrency=args.concurrency,end=end,
                         reference=reference.name,patch_sha256=run.sha(args.patch))
        variant=folder/'variant.json'
        if variant.exists() and run.read(variant)!=description:
            raise ValueError('Variant configuration changed; keep original session')
        if not variant.exists():
            run.write(variant,description)
        manifest=run.session(args,folder)
        for key,value in base['config'].items():
            if key!='sources' and manifest['config'][key]!=value:
                raise ValueError('Changed paired configuration '+key)
        job=replace(original.trial('aero'),concurrency=args.concurrency)
        path=folder/'runs'/job.key
        done=path/'done.json'
        if not done.is_file():
            if path.exists():
                raise FileExistsError('Inspect incomplete variant arm before retry')
            if end-time.time()<8100 or (folder/'STOP').exists():
                raise InterruptedError('Preserve allocation closeout reserve or operator stop')
            run.event(folder,'starting',trial=job.key,concurrency=args.concurrency,variant=args.variant)
            run.run_one(args,folder,job,manifest)
        item=export.read_run(done)
        row=item[0]
        pb.check(row['code_sha']==manifest['code_sha'] and row['workload_sha256']==original.REGROUPED,
                 'Variant result revision or workload mismatch')
        pb.verify_service(path,row,concurrency=args.concurrency)
        events=pb.timings(path,row)
        matched=output_agreement(item,control,events,reference_events)
        if flags['AERO_VERIFY_MIGRATION_BYTES']=='1':
            audit_bytes(path,row['commits'])
        run.event(folder,'checked',trial=job.key,variant=args.variant,matched=matched,requests=8192,
                  req_s=row['requests_per_s'],commits=row['commits'],drain_gap_ms=row['drain_gap_ms'])
        if matched!=8192:
            raise ValueError('Variant output mismatch; retain diagnostics before further timing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True)
    p.add_argument('--preflight',type=Path,required=True)
    p.add_argument('--patch',type=Path,required=True)
    p.add_argument('--concurrency',type=int,choices=(64,128,256),required=True)
    p.add_argument('--variant',choices=FLAGS,required=True)
    p.add_argument('--port',type=int,default=31080)
    args=p.parse_args()
    args.root=args.root.resolve()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    launch(args)
