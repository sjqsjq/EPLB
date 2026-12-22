"""Run the missing default adaptive arm on the same sources as Fixed16/32/64."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import signal
import sys
import time


def main(args):
    sys.path.insert(0,str(args.code/'B300'))
    import qwen_dual_supplement as supplement
    import qwen_extended_arm as arm
    run,pb,export=supplement.run,supplement.pb,supplement.export
    private=(args.root/'private').resolve()
    old=private/'q235-prover-book-01'
    fixed=private/'q235-prover-book-128-fixed16'
    reference=run.read(fixed/'manifest.json')
    folder=private/'q235-prover-book-128-adaptive'
    job=supplement.extension.original.trial('aero')
    path=folder/'runs'/job.key
    end=supplement.extension.check_extension(args,run.read(private/'q235-prefill-01/manifest.json'),run.read(old/'manifest.json'))
    controls=('fixed16','fixed32','fixed64','datafore','moetuner')

    def verify():
        actual=run.read(folder/'manifest.json')
        pb.check(actual['code_sha']==reference['code_sha'] and actual['config']==reference['config'],
                 'Adaptive and fixed source manifests differ')
        record=export.read_run(path/'done.json'); row=record[0]
        pb.verify_service(path,row,concurrency=128)
        pb.check(row['sampled_forwards']>0 and row['searches']>0 and row['commits']>0 and not row['staging_skips'],
                 'Missing actual adaptive sampling, planning or migration')
        events=pb.timings(path,row)
        for control in controls:
            src=private/f'q235-prover-book-128-{control}'
            manifest=run.read(src/'manifest.json')
            pb.check(manifest['config']==reference['config'] and manifest['code_sha']==reference['code_sha'],
                     'Previously measured control uses different base sources')
            old_path=src/'runs'/f'prefill-prover_book-01-{control}'
            other=export.read_run(old_path/'done.json')
            supplement.verify_service(old_path,other[0],concurrency=128)
            pb.check(supplement.variant.output_agreement(record,other,events,pb.timings(old_path,other[0]))==8192,
                     'Adaptive and measured control outputs differ')
        return row

    if args.report_out:
        row=verify()
        result,pair,_,_=arm.report(folder,args.report_out,'aero',128,identity_folder=old,early_cohorts=True)
        pb.check(pair['matching_requests']==8192,'Original Identity mismatch')
        with (args.report_out/'provenance.md').open('a') as stream:
            stream.write(f'\nDefault adaptive, unmodified original runtime. All 98 base source hashes and '
                         f'deployment parameters match the three prior Fixed controls at `{row["code_sha"]}`. '
                         'Five accepted control arms and original Identity all match the 8192 outputs. '
                         'Calibrated static controls have an independent placement-specific loader overlay.\n')
        if args.compare_out:
            metrics=('requests_per_s','mean_ttft_ms','p90_ttft_ms','p50_ttft_ms','p95_ttft_ms','p99_ttft_ms')
            def segments(report):
                with (report/'segments.csv').open() as fp:
                    return {r['domain']:r for r in csv.DictReader(fp)}
            new=segments(args.report_out);pairs=[]
            for control in controls:
                other=segments(args.report_out.parent/f'q235-prover-book-128-{control}')
                for domain in new:
                    row=dict(baseline=control,control='adaptive',domain=domain,requests=new[domain]['requests'],
                             matching_outputs=new[domain]['matching_requests'])
                    for metric in metrics:
                        a,b=float(other[domain][metric]),float(new[domain][metric])
                        row.update({f'baseline_{metric}':a,f'adaptive_{metric}':b,f'change_pct_{metric}':100*(b/a-1)})
                    pairs.append(row)
            args.compare_out.mkdir(parents=True,exist_ok=False)
            pb.save(args.compare_out/'pairs.csv',list(pairs[0]),pairs)
            (args.compare_out/'provenance.md').write_text(
                '# C128 default adaptive versus fixed cadence and independently calibrated placements\n\n'
                'All six measured arms have equal base source and deployment manifests and exact ordered output '
                'agreement. The two calibrated static controls use verified independent placement-specific loader '
                'overlays. Fixed cadence changes the automatic window policy; it does not change the runtime source. '
                'Full throughput and mean TTFT are primary; P90 and all other measured quantiles are retained. '
                'Single independent arm per method. See each arm for actual migration counts and KV evidence.\n')
        print(result['requests_per_s'],pair['matching_requests']);return

    args.model=Path(reference['config']['model']);args.model_id='q235';args.baselines='default'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if folder.is_symlink() or folder.resolve().parent!=private:
            raise ValueError('Invalid adaptive session directory')
        folder.mkdir(exist_ok=True)
        supplement.extension.copy_stream(old,folder)
        manifest=run.session(args,folder)
        pb.check(manifest['code_sha']==reference['code_sha'] and manifest['config']==reference['config'],
                 'Adaptive and Fixed16 source manifests differ')
        if not (path/'done.json').exists():
            if path.exists() or (folder/'STOP').exists() or end-time.time()<8100:
                raise ValueError('Preserve earlier arm or closeout reserve')
            run.event(folder,'starting',trial=job.key,control='adaptive',concurrency=128)
            run.run_one(args,folder,job,manifest)
        row=verify()
        run.event(folder,'checked',trial=job.key,control='adaptive',matched=8192,req_s=row['requests_per_s'],commits=row['commits'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--code',type=Path,required=True)
    parser.add_argument('--preflight',type=Path,required=True);parser.add_argument('--until',required=True)
    parser.add_argument('--confirmed',action='store_true',required=True);parser.add_argument('--port',type=int,default=31080)
    parser.add_argument('--report-out',type=Path);parser.add_argument('--compare-out',type=Path)
    os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    main(parser.parse_args())
