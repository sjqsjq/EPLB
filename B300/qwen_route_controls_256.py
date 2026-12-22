"""Deploy same-source calibrated static controls and audit LOCAL-060 service arms."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import shutil
import signal
import sys


def launch(args):
    sys.path.insert(0,str(args.code/'B300'))
    import qwen_dual_supplement as supplement
    from qwen_extra import PROOF
    from patch_first_wave_trace import replace_once
    run,pb=supplement.run,supplement.pb
    args.root=args.root.resolve();args.concurrency=256
    def static_args(options,folder,trial,original):
        path=args.root/'private'/options.calibration/(trial.method+'.json')
        stats=run.read(path.with_suffix('.stats.json'));table=run.read(path)['physical_to_logical_map']
        if run.sha(path)!=stats['sha256'] or len(table)!=94 or any(sorted(row)!=list(range(128)) for row in table):
            raise ValueError('Invalid independent calibrated layout')
        target=args.root/'runtime'/folder.name
        shutil.copytree(args.runtime/'sglang',target/'sglang',ignore=shutil.ignore_patterns('__pycache__'))
        runner=target/'sglang/srt/model_executor/model_runner.py'
        source=replace_once(runner.read_text(),'        self.load_model()','        self.load_model()'+PROOF)
        compile(source,str(runner),'exec');runner.write_text(source)
        _,cmd,env=original(replace(trial,method='identity'),options.model,options.port)
        cmd+=['--init-expert-location',str(path)]
        env.update(PYTHONPATH=str(target)+os.pathsep+os.environ['PYTHONPATH'])
        run.write(folder/'static.json',dict(mapping=stats['sha256'],runner=run.sha(runner),calibration=options.calibration,
                                          base_source=run.sha(args.runtime/'sglang/srt/model_executor/model_runner.py')))
        return 'static',cmd,env
    supplement.qwen_extra.static_args=static_args
    supplement.launch(args)


def report(args):
    import qwen_dual_supplement as supplement
    import qwen_variant_report as variant
    import qwen_route_production_report as production
    run,pb,export=supplement.run,supplement.pb,supplement.export
    private=args.root/'private';label=f'q235-prover-book-256-{args.control}'
    folder=private/label;prepared=private/'q235-prover-book-256-ipc-round-late-prepare-8'
    ref=private/'q235-prover-book-256-post-kv-baselines'
    method=supplement.method_for(args.control);path=folder/'runs'/f'prefill-prover_book-01-{method}'
    info=run.read(folder/'supplement.json');manifest=run.read(folder/'manifest.json');base=run.read(prepared/'manifest.json')
    if args.control in ('fixed16','fixed32','fixed64','datafore','moetuner','static8','eplb8','static32','eplb32'):
        pb.check(manifest['code_sha']==base['code_sha'] and manifest['config']==base['config'],'Not the pinned prepared base deployment')
    record=export.read_run(path/'done.json');row=record[0]
    supplement.verify_service(path,row,concurrency=256);supplement.verify_control(path,args.control,row)
    old=export.read_run(ref/'runs/prefill-prover_book-01-identity/done.json')
    events=pb.timings(path,row);refs=pb.timings(ref/'runs/prefill-prover_book-01-identity',old[0])
    pb.check(supplement.variant.output_agreement(record,old,events,refs)==8192,'Exact ordered output gate failed')
    # Existing reporter preserves measured windows, segments, telemetry, KV and all historical controls.
    from qwen_extended_arm import report as arm_report
    row,pair,kv,error=arm_report(folder,args.out,method,256,identity_folder=ref,early_cohorts=True,verify=supplement.verify_service)
    pb.check(pair['matching_requests']==8192 and kv is not None and error is None,'Output/capacity audit failed')
    if method in ('fixed16','fixed32','fixed64','aero'):
        startup=production.post_kv(path,True)
        pb.save(args.out/'post_kv_startup.csv',list(startup[0]),startup)
        if row['commits']:
            phases,plans=variant.profile(path,row['commits'],True,pb.timeline(path,events,row))
            pb.save(args.out/'profile.csv',list(phases[0]),phases);pb.save(args.out/'planning.csv',list(plans[0]),plans)
    with (args.out/'provenance.md').open('a') as f:
        f.write(f'\nLOCAL-060 control {args.control}, full pinned source hash {manifest["code_sha"]}, frozen 8192 order verified. Control metadata {info}. Actual migration and prewarm evidence is present for AERO controls; independent calibrated static controls use a placement-specific loader proof on the same base service source. All performance observations are directly timed.\n')
    print(row['requests_per_s'],row['commits'],row['committed_pairs'],kv['min_kv_pool_tokens'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--code',type=Path);p.add_argument('--runtime',type=Path)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--preflight',type=Path);p.add_argument('--until');p.add_argument('--confirmed',action='store_true')
    p.add_argument('--control',choices=('fixed16','fixed32','fixed64','raw','padded','datafore','moetuner','static8','eplb8','static32','eplb32'),required=True)
    p.add_argument('--port',type=int,default=31080);p.add_argument('--out',type=Path)
    a=p.parse_args();os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if a.out:
        report(a)
    else:
        if a.control not in ('datafore','moetuner') or not (a.code and a.runtime and a.preflight and a.until and a.confirmed):
            p.error('Static launch requires pinned code, runtime, strict preflight, deadline and confirmation')
        launch(a)
