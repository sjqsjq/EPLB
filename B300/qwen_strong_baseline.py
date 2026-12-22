"""Run or report zero-replica controls on the exact accepted C128 round runtime."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import sys
import time


def main(args):
    # All serving, client and manifest code comes from the pinned round worktree.
    sys.path.insert(0, str(args.round_code / 'B300'))
    import qwen_dual_supplement as supplement
    import qwen_extended_variant as variant
    import qwen_variant_report as variant_report
    import qwen_extended_arm as arm
    run, pb, export = supplement.run, supplement.pb, supplement.export
    private = (args.root / 'private').resolve()
    old = private / 'q235-prover-book-01'
    round_folder = private / 'q235-prover-book-128-ipc-round'
    round_manifest = run.read(round_folder / 'manifest.json')
    round_info = run.read(round_folder / 'variant.json')
    flags = variant.variant_flags('round')
    pb.check(round_info['flags'] == flags, 'Unexpected accepted round configuration')
    round_path = round_folder / 'runs/prefill-prover_book-01-aero'
    ref = export.read_run(round_path / 'done.json')
    pb.verify_service(round_path, ref[0], concurrency=128)
    ref_events = pb.timings(round_path, ref[0])
    folder = private / f'q235-prover-book-128-strong-{args.control}'
    method = supplement.method_for(args.control)
    job = supplement.extension.original.trial(method)
    path = folder / 'runs' / job.key
    end = supplement.extension.check_extension(args, run.read(private/'q235-prefill-01/manifest.json'),
                                                run.read(old/'manifest.json'))
    config = dict(control=args.control, concurrency=128, flags=flags,
                  patch_sha256=round_info['patch_sha256'], end=end)

    def validate():
        manifest = run.read(folder / 'manifest.json')
        pb.check(manifest['config'] == round_manifest['config'] and
                 manifest['code_sha'] == round_manifest['code_sha'], 'Round runtime or client sources differ')
        pb.check(run.read(folder/'strong.json') == config, 'Changed control configuration')
        record = export.read_run(path/'done.json'); row = record[0]
        pb.verify_service(path,row,concurrency=128)
        supplement.verify_control(path,args.control,row)
        pb.check(variant.output_agreement(record,ref,pb.timings(path,row),ref_events) == 8192,
                 'Control and round output mismatch')
        pb.check(export.compare(record, ref)['matching_requests'] == 8192, 'Unmatched direct control pair')
        return row

    if args.report_out:
        row = validate()
        result, pair, _, _ = arm.report(folder,args.report_out,method,128,identity_folder=old,early_cohorts=True)
        pb.check(pair['matching_requests']==8192, 'Original Identity output mismatch')
        startup = variant_report.startup(folder,path,False,row['staging_mib'] * 1024**2)
        pb.save(args.report_out/'startup.csv',list(startup[0]),startup)
        with (args.report_out/'provenance.md').open('a') as stream:
            stream.write(f'\nZero-replica `{args.control}`; actual complete source manifest equals the accepted round '
                         f'run at `{round_manifest["code_sha"]}`. Runtime flags `{flags}`, patch `{round_info["patch_sha256"]}`. '
                         'Same-revision round and original Identity outputs both match all 8192 requests. '
                         'Native baselines have zero AERO migration and zero prebuilt staging.\n')
        print(result['requests_per_s'], pair['matching_requests'])
        return

    args.model = Path(round_manifest['config']['model']); args.model_id = 'q235'; args.baselines = 'default'
    os.environ.update(flags)
    os.environ['B300_STATIC_PROFILE'] = str(run.HERE/'profiles/logical_count_235b.json')
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if folder.is_symlink() or folder.resolve().parent != private:
            raise ValueError('Invalid control directory')
        folder.mkdir(exist_ok=True)
        supplement.extension.copy_stream(old,folder)
        if not (folder/'strong.json').exists():
            run.write(folder/'strong.json',config)
        manifest = run.session(args,folder)
        pb.check(manifest['config'] == round_manifest['config'] and
                 manifest['code_sha'] == round_manifest['code_sha'], 'Round runtime or client sources differ')
        if not (path/'done.json').exists():
            if path.exists() or (folder/'STOP').exists() or end-time.time() < 8100:
                raise ValueError('Preserve earlier arm or closeout reserve')
            original = run.command
            def command(trial, model, port):
                kind, cmd, env = original(trial, model, port)
                index = cmd.index('--ep-num-redundant-experts') + 1
                pb.check(cmd[index] == '16', 'Unexpected original capacity')
                cmd[index] = '0'
                return kind, cmd, env
            run.command = command
            try:
                run.event(folder,'starting',trial=job.key,control=args.control,concurrency=128)
                run.run_one(args,folder,job,manifest)
            finally:
                run.command = original
        row = validate()
        run.event(folder,'checked',trial=job.key,control=args.control,matched=8192,req_s=row['requests_per_s'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--round-code', type=Path, required=True)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--until', required=True)
    parser.add_argument('--confirmed', action='store_true', required=True)
    parser.add_argument('--control', choices=('static0','eplb0'), required=True)
    parser.add_argument('--port', type=int, default=31080)
    parser.add_argument('--report-out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main(args)
