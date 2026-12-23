"""Conditional V3 fixed and formal gates after actual initialized-dummy serial proof."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import time

import run
import model_sparse_handle_service as service
from model_sparse_probe_diagnostic import use_cached_dummy
from patch_native_rank_reduce import skip_unused_virtual_groups
from model_v3_cached_drive import assess as assess_drive


def configure():
    service.CASES['v3']=('03','09','v3-rank-exact-cohort-runtime-03','03','book')


def prepare(root):
    private,original,folder,_,_=service.paths(root,'v3')
    previous=private/'v3-fixed-cohort-08'
    serial=private/'v3-cached-drive-01'
    verify=private/'v3-cached-drive-01-gate-validation'
    if verify.exists():
        raise FileExistsError('Preserve previous actual drive gate verification')
    if not assess_drive(root,verify):
        raise ValueError('Real drive and initialized-dummy serial gate failed')
    audit=run.read(serial/'audit.json')
    config=run.read(previous/'cohorts.json')
    service.reference_controls(original,config)
    folder.mkdir(exist_ok=False)
    run.write(folder/'cohorts.json',config)
    hashes={}
    for runtime in ('fixed-runtime','formal-runtime'):
        target=folder/runtime
        shutil.copytree(previous/runtime,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
        skip_unused_virtual_groups(target/'sglang')
        use_cached_dummy(target/'sglang')
        moe=target/'sglang/srt/layers/moe'
        hashes[runtime]={name:run.sha(moe/name) for name in ('token_dispatcher/deepep.py','sparse_native_reduce.py','sparse_exchange.py')}
    manifest=run.read(previous/'manifest.json')
    manifest.update(preallocated_initialized_dummy=True,unused_virtual_groups_skipped=True,
                    actual_serial_probe_count=24,actual_serial_probe_file_sha256=run.sha(serial/'serial.json'),
                    actual_drive_gate_sha256=run.sha(verify/'gate.json'),
                    actual_serial_probe_pairs=audit['committed_pairs'],patched_runtime_sha256=hashes)
    run.write(folder/'manifest.json',manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','fixed','formal','report-fixed','report'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--domain',choices=('prover','book'))
    parser.add_argument('--until')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    configure()
    if args.action=='prepare':
        prepare(args.root)
    elif args.action=='report-fixed':
        service.report_fixed(args.root,'v3',args.out)
    elif args.action=='report':
        service.report_formal(args.root,'v3',args.domain,'aero',args.out)
    else:
        def interrupted(*_):
            raise TimeoutError('V3 repaired arm interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        end=run.deadline(args.until)
        if end-time.time()<8100:
            raise RuntimeError('Startup reserve reached')
        if args.action=='fixed':
            service.fixed(args.root,'v3',end)
        else:
            service.formal(args.root,'v3',args.domain,end)
