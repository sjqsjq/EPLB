"""Independent Flash16 drained dual AERO using previously accepted identical native controls."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import signal

import run
import model_sparse_dual_service as dual
from model_bounded_sparse_flash import configure,policy
from model_formal_arm_report import write_csv


def prepare(root):
    single,folder,stream=dual.location(root,'v41flash')
    for domain in ('prover','book'):
        if not run.read(single/f'{domain}-aero/bounded-policy-gate.json')['passed']:
            raise ValueError('Single-domain actual bounded policy gate failed')
    previous=folder.parent/'v41flash-sparse-dual-15'
    prior=run.read(previous/'manifest.json')
    current=run.read(single/'manifest.json')
    if prior['model_manifest']['model_revision']!=current['model_revision'] or prior['model_manifest']['index_sha256']!=current['index_sha256']:
        raise ValueError('Prior dual control model differs')
    dual.prepare(root,'v41flash')
    manifest=run.read(folder/'manifest.json')
    if manifest['workload_sha256']!=prior['workload_sha256']:
        raise ValueError('Prior dual control stream differs')
    for arm in ('identity','repeat'):
        (folder/arm).symlink_to(previous/arm,target_is_directory=True)
    if dual.assess(root,'v41flash','identity')[0]['scope']!='native' or dual.assess(root,'v41flash','repeat')[0]['scope']!='validated_control':
        raise ValueError('Reused actual dual native correctness gate failed')
    manifest.update(native_dual_reference=previous.name,native_dual_control_reuse=True)
    run.write(folder/'manifest.json',manifest)


def report(root,out):
    _,folder,_=dual.location(root,'v41flash')
    dest=folder/'aero'
    dual.report(root,'v41flash','aero',out)
    for name in ('bounded-policy-gate.json','bounded-policy-windows.csv','sampling-startup.csv'):
        if (dest/name).is_file():
            shutil.copyfile(dest/name,out/name)
    if not (dest/'bounded-policy-gate.json').is_file() or not run.read(dest/'bounded-policy-gate.json')['passed']:
        with (out/'summary.csv').open() as fp:
            rows=list(csv.DictReader(fp))
        for row in rows:
            row.update(scope='diagnostic',validated_requests_per_s='')
        write_csv(out/'summary.csv',rows)
    with (out/'provenance.md').open('a') as fp:
        fp.write('Flash16 unique bounded sparse-count policy; both independent single-domain gates and actual policy '
                 'startup/caps passed. Reuses the two already verified Flash15 frozen dual native controls: '
                 'same model, same test stream, native path unchanged by the inactive AERO controller and sparse '
                 'variant. Actual dual AERO must match both native outputs and capacity, with effective stride2, '
                 '32/16 windows, 32-pair and 8-layer caps. No redundant native measurements are claimed.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--until')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    configure()
    if args.action=='prepare':
        prepare(args.root)
    elif args.action=='report':
        report(args.root,args.out)
    else:
        def interrupted(*_):
            raise TimeoutError('Bounded dual arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        _,folder,_=dual.location(args.root,'v41flash')
        dest=folder/'aero'
        try:
            dual.launch(args.root,'v41flash','aero',run.deadline(args.until))
        finally:
            if (dest/'server.log').is_file():
                passed=policy(dest)
        if not passed:
            raise RuntimeError('Actual dual bounded policy gate failed')
