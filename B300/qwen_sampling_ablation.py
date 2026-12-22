"""Run and verify isolated QUIET sampling and RECOVER cadence controls."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

CONTROLS={'control':(4,8),'quiet1':(1,8),'recover16':(4,16)}
LOG=re.compile(r'\[AERO-SAMPLING-CONTROL\] quiet_interval=(\d+) recover_window=(\d+)')


def verify_control(path,control,pb):
    values={}
    for line in (path/'server.log').open(errors='replace'):
        rank=pb.engine._RANK.search(line);m=LOG.search(line)
        if rank and m:
            r=int(rank[1])
            pb.check(r not in values,'Duplicate sampling control evidence')
            values[r]=(int(m[1]),int(m[2]))
    pb.check(set(values)==set(range(8)) and all(v==CONTROLS[control] for v in values.values()),'Sampling control not active on all eight ranks')


def launch(args):
    sys.path.insert(0,str(args.code/'B300'))
    import qwen_extended as extension
    import qwen_extended_variant as variant
    run,pb,export=extension.run,extension.pb,extension.export
    private=(args.root/'private').resolve();old=private/'q235-prover-book-01'
    base=run.read(private/'q235-prefill-01/manifest.json');end=extension.check_extension(args,base,run.read(old/'manifest.json'))
    prepared=run.read(private/'q235-prover-book-256-ipc-round-late-prepare-8/manifest.json')
    args.model=Path(base['config']['model']);args.model_id='q235';args.baselines='default'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    flags=variant.variant_flags('round-late-prepare-8');quiet,recover=CONTROLS[args.control]
    flags.update(AERO_QUIET_SAMPLE_INTERVAL=str(quiet),AERO_RECOVER_TRACK_WINDOW='1' if recover==16 else '0')
    os.environ.update(flags)
    folder=private/f'q235-prover-book-256-sampling-{args.control}'
    from dataclasses import replace
    job=replace(extension.original.trial('aero'),concurrency=256)
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder.mkdir(exist_ok=True);extension.copy_stream(old,folder)
        manifest=run.session(args,folder)
        pb.check(manifest['code_sha']==prepared['code_sha'] and all(manifest['config'][k]==v for k,v in prepared['config'].items() if k!='sources'),'Changed base serving deployment')
        if args.control!='control':
            ref=run.read(private/'q235-prover-book-256-sampling-control/manifest.json')
            pb.check(manifest['config']==ref['config'] and manifest['code_sha']==ref['code_sha'],'Different sampling overlay')
        description=dict(control=args.control,flags=flags,source_sha256=manifest['config']['sources'])
        if (folder/'ablation.json').exists():
            pb.check(run.read(folder/'ablation.json')==description,'Changed sampling flag configuration')
        else:
            run.write(folder/'ablation.json',description)
        path=folder/'runs'/job.key
        if not (path/'done.json').exists():
            if path.exists() or end-time.time()<8100 or (folder/'STOP').exists():
                raise RuntimeError('Preserve incomplete trial or closeout reserve')
            run.event(folder,'starting',trial=job.key,control=args.control,concurrency=256)
            run.run_one(args,folder,job,manifest)
        record=export.read_run(path/'done.json');row=record[0];pb.verify_service(path,row,concurrency=256)
        verify_control(path,args.control,pb)
        identity=private/'q235-prover-book-256-post-kv-baselines/runs/prefill-prover_book-01-identity'
        ref_record=export.read_run(identity/'done.json')
        pb.check(variant.output_agreement(record,ref_record,pb.timings(path,row),pb.timings(identity,ref_record[0]))==8192,'Ordered output gate failed')
        run.event(folder,'checked',trial=job.key,control=args.control,matched=8192,requests=8192,req_s=row['requests_per_s'],commits=row['commits'])


def report(args):
    import qwen_prover_book_report as pb
    import qwen_variant_report as variant
    import qwen_route_production_report as production
    from qwen_extended_arm import report as arm_report
    private=args.root/'private';folder=private/f'q235-prover-book-256-sampling-{args.control}'
    ref=private/'q235-prover-book-256-post-kv-baselines';path=folder/'runs/prefill-prover_book-01-aero'
    verify_control(path,args.control,pb)
    row,pair,kv,error=arm_report(folder,args.out,'aero',256,identity_folder=ref,early_cohorts=True)
    pb.check(pair['matching_requests']==8192 and kv is not None and error is None,'Output/capacity gate failed')
    startup=production.post_kv(path,True);pb.save(args.out/'post_kv_startup.csv',list(startup[0]),startup)
    if row['commits']:
        phases,plans=variant.profile(path,row['commits'],True,pb.timeline(path,pb.timings(path,row),row))
        pb.save(args.out/'profile.csv',list(phases[0]),phases);pb.save(args.out/'planning.csv',list(plans[0]),plans)
    with (args.out/'provenance.md').open('a') as f:
        f.write(f'\nLOCAL-061 isolated sampling/cadence control {args.control}, verified actual quiet/recover parameters {CONTROLS[args.control]} on eight ranks. Same frozen 8192 stream and same-source overlay comparison; state transition and search gate source are unchanged. Actual prewarm, plans, migration, KV and window states retained.\n')
    print(row['requests_per_s'],row['commits'],row['committed_pairs'],row['RECOVER'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--code',type=Path);p.add_argument('--root',type=Path,required=True);p.add_argument('--preflight',type=Path)
    p.add_argument('--until');p.add_argument('--confirmed',action='store_true');p.add_argument('--control',choices=CONTROLS,required=True);p.add_argument('--port',type=int,default=31080);p.add_argument('--out',type=Path)
    a=p.parse_args();os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if a.out:report(a)
    elif a.code and a.preflight and a.until and a.confirmed:launch(a)
    else:p.error('Launch requires code, strict preflight, deadline and confirmation')
