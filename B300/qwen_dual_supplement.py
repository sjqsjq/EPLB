"""Frozen two-domain supplemental capacity, fixed cadence, independent static or planner control."""
import argparse
from dataclasses import replace
import fcntl
import os
from pathlib import Path
import re
import signal
import sys
import time

if __package__:
    from . import qwen_extended as extension, qwen_extended_variant as variant, qwen_extra, qwen_extra_report, qwen_extended_arm as arm
else:
    import qwen_extended as extension, qwen_extended_variant as variant, qwen_extra, qwen_extra_report, qwen_extended_arm as arm

run,pb,export=extension.run,extension.pb,extension.export
CONTROLS=('static0','static8','static32','eplb0','eplb8','eplb32','datafore','moetuner','fixed16','fixed32','fixed64','raw','padded')


def method_for(control):
    if control.startswith('static'):
        return 'static'
    if control.startswith('eplb'):
        return 'eplb'
    if control in ('raw','padded'):
        return 'aero'
    return control


def verify_service(path,row,*,concurrency):
    method=row['method']
    if method in qwen_extra.FIXED:
        pb.check(row['model_id']=='q235' and row['suite']=='prefill' and row['scenario']==pb.SCENARIO and
                 (row['ep'],row['requests'],row['input_len'],row['output_len'],row['concurrency'],row['probes'],row['block'])==
                 (8,8192,1024,1,concurrency,0,1),'Expected fixed dual-domain stream')
        actual=pb.engine.audit(path/'server.log','aero')
        pb.check(actual['active'] and all(row[k]==actual[k] for k in export.CHECKS+('migration_outcome',)) and
                 row['commits']>0 and row['issued_plans']==row['commits'] and row['issued_pairs']==row['committed_pairs'] and
                 not row['staging_skips'] and row['FIXED']>0 and not (row['TRACK'] or row['QUIET'] or row['RECOVER']),
                 'Fixed variant did not pass actual sampled/commit evidence')
        qwen_extra_report.audit_ranks(path/'server.log',row)
    elif method in ('datafore','moetuner'):
        pb.verify_service(path,dict(row,method='static'),concurrency=concurrency)
    else:
        pb.verify_service(path,row,concurrency=concurrency)


def verify_control(path,control,row):
    if control.startswith(('static','eplb')):
        redundant=int(re.search(r'\d+$',control).group())
        with (path/'server.log').open(errors='replace') as f:
            pb.check(any('server_args=ServerArgs(' in line and
                         f'ep_num_redundant_experts={redundant},' in line for line in f),
                     'Reported redundant expert count not active')
    if control in ('datafore','moetuner'):
        folder = path.parent.parent
        config = run.read(folder / 'supplement.json')
        proof = qwen_extra_report.audit_static_layout(folder, path / 'server.log')
        pb.check(proof['mapping'] == config['map_sha256'] and
                 proof['calibration'] == config['independent_calibration'],
                 'Loaded static map does not match the independent calibration')
    if control in ('raw','padded'):
        with (path/'server.log').open(errors='replace') as f:
            ranks={int(rank[1]) for line in f if (rank:=pb.engine._RANK.search(line)) and
                   f'[AERO-PLANNER-CONTROL] metric={control}' in line}
        pb.check(ranks==set(range(8)),'Planner metric not proven on all ranks')


def launch(args):
    private=(args.root/'private').resolve()
    old=private/'q235-prover-book-01'
    base=run.read(private/'q235-prefill-01/manifest.json')
    end=extension.check_extension(args,base,run.read(old/'manifest.json'))
    folder=private/f'q235-prover-book-{args.concurrency}-{args.control}'
    reference=old if args.concurrency==128 else private/'q235-prover-book-256'
    identity=reference/'runs/prefill-prover_book-01-identity'
    ref=export.read_run(identity/'done.json')
    pb.verify_service(identity,ref[0],concurrency=args.concurrency)
    ref_events=pb.timings(identity,ref[0])
    args.model=Path(base['config']['model']);args.model_id,args.baselines='q235','default'
    args.preflight=args.preflight or private/'q235.prefill.strict.json'
    args.calibration='q235-calibration-01'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    if args.control in ('raw','padded'):
        os.environ['AERO_RAW_PLANNER']='1' if args.control=='raw' else '0'
    method=method_for(args.control)
    job=replace(extension.original.trial(method),concurrency=args.concurrency)
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if folder.is_symlink() or folder.resolve().parent!=private:
            raise ValueError('Invalid supplement output directory')
        folder.mkdir(exist_ok=True);extension.copy_stream(old,folder)
        config=dict(control=args.control,concurrency=args.concurrency,end=end,reference=reference.name)
        if args.control in ('raw','padded'):
            config['patch_sha256']=run.sha(run.HERE/'variants/dual_raw_planner.patch')
        if args.control in ('datafore','moetuner'):
            config['independent_calibration']=args.calibration
            config['map_sha256']=run.sha(private/args.calibration/(method+'.json'))
        if (folder/'supplement.json').exists():
            pb.check(run.read(folder/'supplement.json')==config,'Supplement configuration changed')
        else:
            run.write(folder/'supplement.json',config)
        manifest=run.session(args,folder)
        for key,value in base['config'].items():
            if key!='sources' and manifest['config'][key]!=value:
                raise ValueError('Changed paired configuration '+key)
        original=run.command
        def command(trial,model,port):
            if args.control in ('datafore','moetuner'):
                return qwen_extra.static_args(args,folder,trial,original)
            kind,cmd,env=original(trial,model,port)
            if args.control.startswith(('static','eplb')):
                i=cmd.index('--ep-num-redundant-experts')+1
                pb.check(cmd[i]=='16','Unexpected original redundancy')
                cmd[i]=re.search(r'\d+$',args.control).group()
            return kind,cmd,env
        path=folder/'runs'/job.key
        done=path/'done.json'
        if not done.is_file():
            if path.exists():
                raise FileExistsError('Preserve incomplete supplement before retry')
            if end-time.time()<8100 or (folder/'STOP').exists():
                raise InterruptedError('Preserve closeout reserve or operator stop')
            run.command=command
            try:
                run.event(folder,'starting',trial=job.key,control=args.control,concurrency=args.concurrency)
                run.run_one(args,folder,job,manifest)
            finally:
                run.command=original
        item=export.read_run(done);row=item[0]
        pb.check(row['code_sha']==manifest['code_sha'],'Supplement code mismatch')
        verify_service(path,row,concurrency=args.concurrency);verify_control(path,args.control,row)
        events=pb.timings(path,row)
        matched=variant.output_agreement(item,ref,events,ref_events)
        run.event(folder,'checked',trial=job.key,control=args.control,matched=matched,requests=8192,
                  req_s=row['requests_per_s'],commits=row['commits'])
        pb.check(matched==8192,'Supplement output mismatch; preserve diagnostics')


def report(folder,out,reference):
    config=run.read(folder/'supplement.json');control=config['control'];method=method_for(control)
    path=folder/'runs'/f'prefill-prover_book-01-{method}'
    item=export.read_run(path/'done.json')
    verify_control(path,control,item[0])
    row,pair,kv,error=arm.report(folder,out,method,config['concurrency'],identity_folder=reference,
                                early_cohorts=True,verify=verify_service)
    events=pb.timings(path,item[0])
    comparisons=[]
    for baseline in pb.METHODS:
        old_path=reference/'runs'/f'prefill-prover_book-01-{baseline}'
        old=export.read_run(old_path/'done.json')
        pb.verify_service(old_path,old[0],concurrency=config['concurrency'])
        matched=variant.output_agreement(item,old,events,pb.timings(old_path,old[0]))
        comparisons.append(dict(control=control,historical_baseline=baseline,baseline_revision=old[0]['code_sha'],
            baseline_req_s=old[0]['requests_per_s'],supplement_req_s=row['requests_per_s'],
            throughput_change_pct=100*(row['requests_per_s']/old[0]['requests_per_s']-1),
            p95_change_pct=100*(row['p95_ttft_ms']/old[0]['p95_ttft_ms']-1),matching_requests=matched))
    pb.save(out/'historical.csv',list(comparisons[0]),comparisons)
    with (out/'provenance.md').open('a') as f:
        f.write(f'\nSupplement control `{config}`, fixed two-domain stream. Comparisons to an earlier code revision are historical; identical token output is verified separately. Static and dynamic redundant counts have different physical capacity.\n')
    return row,pair


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True)
    p.add_argument('--control',choices=CONTROLS,required=True);p.add_argument('--concurrency',type=int,choices=(128,256),required=True)
    p.add_argument('--preflight',type=Path);p.add_argument('--port',type=int,default=31080)
    p.add_argument('--report-out',type=Path)
    args=p.parse_args();args.root=args.root.resolve();os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.report_out:
        private=args.root/'private';folder=private/f'q235-prover-book-{args.concurrency}-{args.control}'
        reference=private/('q235-prover-book-01' if args.concurrency==128 else 'q235-prover-book-256')
        row,pair=report(folder,args.report_out,reference);print(row['requests_per_s'],pair['matching_requests'])
    else:
        launch(args)
