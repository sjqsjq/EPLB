"""Isolated C128 diagnostic with a collective Book-start weight/state gate."""
import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
from contextlib import ExitStack
from datetime import datetime, timezone
import statistics
import subprocess
import sys
import time

LAYOUT_SHA = 'd97cf8976099b3446d56ead2e0819e89b7058072cc7a1aa9d18b6b1815339380'
GATE = re.compile(r'\[AERO-DIAG-BOOK-BOUNDARY\] layout_sha256=([a-f0-9]{64}) state=TRACK forward=0 sample_interval=1 pending=0 counts_zero=1 reference_empty=1 mode=(freeze|adapt) weight_sha256=([a-f0-9]{64}) hash_gate_ms=([\d.]+)')


RENEWED_END = datetime(2026, 12, 26, 3, 8, 21, tzinfo=timezone.utc).timestamp()


def admission(args, private, end):
    """The old allocation and archives stay immutable. Caller owns the GPU reservation."""
    work = args.renewed_work.resolve(strict=True)
    if not args.early or not args.confirmed or not 0 < args.kv_target <= 990272 or args.kv_target % 64:
        raise ValueError('Require early RPC and a common positive 64-aligned cap <= 990272')
    if work == private or private in work.parents or not work.is_dir() or (work/'STOP').exists():
        raise ValueError('Use a new private directory on the authorized model disk')
    if shutil.disk_usage(work).free < 2 * 1024**3:
        raise OSError('Insufficient free space')
    needed = (2 if args.mode == 'freeze' else 1) * 960 + 900
    if not time.time() + needed <= end <= RENEWED_END:
        raise ValueError('Insufficient time or invalid renewed deadline')
    gpu_ids = subprocess.check_output(['nvidia-smi','--query-gpu=index','--format=csv,noheader'],text=True)
    owners = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if len(set(gpu_ids.strip().splitlines())) != 8 or owners.strip():
        raise RuntimeError('Require eight available GPUs in the current allocation')
    return work


def verify_startup(log, target):
    """Called on readiness, before run_one is permitted to start the measured client."""
    seen = {}
    for line in log.read_text(errors='replace').splitlines():
        match = re.search(r'KV Cache is allocated\. #tokens: (\d+)', line)
        if not match:
            continue
        rank = re.search(r'\bEP(\d+)(?: PID\d+)?\]', line)
        if not rank or int(rank[1]) in seen or int(match[1]) != target:
            raise ValueError('Actual KV differs, duplicate or missing EP id before measurement')
        seen[int(rank[1])] = int(match[1])
    if set(seen) != set(range(8)):
        raise ValueError('Incomplete eight-rank KV evidence before measurement')
    return [seen[k] for k in range(8)]


def book_progress(events):
    book = events[4096:]
    if len(book) != 4096:
        raise ValueError('Incomplete Book input')
    origin = min(e[0] for e in book)
    times = sorted(e[1] - origin for e in book)
    if not times[0] > 0 or times[-1] == times[511]:
        raise ValueError('Invalid Book timings')
    return [dict(completed=k,elapsed_s=times[k-1],throughput=k/times[k-1],
                 seconds_since_512=times[k-1]-times[511] if k > 512 else '')
            for k in range(128,4097,128)]


def main(args):
    if not getattr(args, 'renewed_work', None):
        return measure(args)
    private = (args.root/'private').resolve(strict=True)
    with ExitStack() as locks:
        for filename in ('route-baselines-next.lock', '.campaign.lock'):
            lock = locks.enter_context((private/filename).open('rb'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return measure(args)


def measure(args):
    sys.path.insert(0,str(args.code/'B300'))
    import qwen_extended as extension
    import qwen_extended_variant as variant
    import qwen_route_production_report as production
    import qwen_extra_report as extra
    import qwen_prover_book_capacity as capacity
    original=extension.original; run,pb,export=extension.run,extension.pb,extension.export
    private=(args.root/'private').resolve()
    old=private/'q235-prover-book-01'
    base=run.read(private/'q235-prefill-01/manifest.json')
    renewed = getattr(args, 'renewed_work', None) is not None
    if renewed:
        if any(m['end'] != extension.OLD_END for m in (base, run.read(old/'manifest.json'))):
            raise ValueError('Unexpected archived input session')
        end = run.deadline(args.until)
        work = admission(args, private, end)
        args.archive_reserve_seconds = 900
    else:
        work = private
        end=extension.check_extension(args,base,run.read(old/'manifest.json'))
    args.model=Path(base['config']['model']); args.model_id='q235'; args.baselines='default'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    layout=run.read(args.layout)['physical_to_logical_map']
    import numpy as np
    if (len(layout)!=94 or any(sorted(r)!=list(range(128)) for r in layout) or
        hashlib.sha256(np.asarray(layout,dtype=np.int64).tobytes()).hexdigest()!=LAYOUT_SHA):
        raise ValueError('Unexpected fixed historical no-replica layout')
    suffix='02' if args.early else '01'
    folder=work/f'q235-book-boundary-128-{args.mode}-{suffix}'
    parent=work/f'q235-book-boundary-128-freeze-{suffix}'
    expected_weights=parent/'boundary-weights.json'
    marker=folder/'boundary.marker'; routes=folder/'routes.jsonl'
    if args.mode=='adapt' and not (parent/'checked.json').exists():
        raise ValueError('Freeze must pass live gate and exact outputs before adapt')
    if renewed and args.out.exists():
        raise FileExistsError('Never overwrite a previous report')
    folder.mkdir(mode=0o700, exist_ok=not renewed)
    extension.copy_stream(old,folder)
    flags=variant.variant_flags('round-late-prepare-8')
    flags.update(AERO_DIAG_BOOK_MODE=args.mode,AERO_DIAG_BOUNDARY_FILE=str(marker),
                 AERO_DIAG_LAYOUT_SHA256=LAYOUT_SHA,AERO_DIAG_WEIGHT_FILE=str(expected_weights),AERO_DIAG_ROUTES_FILE=str(routes))
    if args.early:
        flags['AERO_DIAG_EARLY_GATE']='1'
        if args.mode=='adapt':
            previous=run.read(parent/'checked.json')['startup_kv']
            pb.check(len(previous)==8 and len(set(previous))==1,'Invalid frozen KV reference')
            flags['AERO_DIAG_EXPECTED_KV_TOKENS']=str(previous[0])
    if renewed:
        if args.mode == 'adapt' and set(previous) != {args.kv_target}:
            raise ValueError('Freeze KV differs from the requested common cap')
        flags['AERO_DIAG_EXPECTED_KV_TOKENS'] = str(args.kv_target)
    os.environ.update(flags)
    job=replace(original.trial('aero'),suite='confirm')
    path=folder/'runs'/job.key
    with ExitStack() as stack:
        if not renewed:
            lock = stack.enter_context((private/'.campaign.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=run.session(args,folder)
        if path.exists() or marker.exists() or routes.exists() or (args.mode=='freeze' and expected_weights.exists()):
            raise FileExistsError('Preserve earlier diagnostic arm')
        if renewed:
            admission(args, private, end)
        elif end-time.time()<8100:
            raise RuntimeError('Closeout reserve')
        run.write(folder/'diagnostic.json',dict(mode=args.mode,layout_sha256=LAYOUT_SHA,flags=flags,
                 manifest_source=manifest['code_sha'],layout_file_sha256=run.sha(args.layout)))
        command, original_ready = run.command, run.ready
        def matched_ready(proc, url, model, log, limit):
            original_ready(proc, url, model, log, limit)
            values = verify_startup(log, args.kv_target)
            run.write(folder/'preclient-kv.json',dict(tokens=values,checked=run.utc(),pid=proc.pid))
        def fixed_command(trial,model,port):
            kind,argv,env=command(trial,model,port)
            argv+=['--init-expert-location',str(args.layout)]
            if renewed:
                if '--max-total-tokens' in argv:
                    raise ValueError('Duplicate KV cap')
                argv += ['--max-total-tokens', str(args.kv_target)]
            return kind,argv,env
        try:
            run.command=fixed_command
            if renewed:
                run.ready=matched_ready
            run.event(folder,'starting',trial=job.key,mode=args.mode)
            run.run_one(args,folder,job,manifest)
        finally:
            run.command,run.ready=command,original_ready
        item=export.read_run(path/'done.json'); row=item[0]; events=pb.timings(path,row)
        early_ack=None
        if args.early:
            early_ack=run.read(Path(str(marker)+'.ack.json'))
            statuses=early_ack['ranks']
            pb.check([x['rank'] for x in statuses]==list(range(8)) and all(x['ready'] and x['all_idle'] for x in statuses) and
                     early_ack['polls']>0 and max(e[1] for e in events[:4096])<=early_ack['gate_start_s']<=early_ack['gate_ack_s']<=min(e[0] for e in events[4096:]),
                     'No verified drained pre-submission control gate')
        ref=export.read_run(old/'runs/prefill-prover_book-01-identity/done.json')
        ref_events=pb.timings(old/'runs/prefill-prover_book-01-identity',ref[0])
        pb.check(all(row[k]==ref[0][k] for k in export.GROUP if k not in ('code_sha','suite')) and
                 [e[3] for e in events]==[e[3] for e in ref_events] and item[1]==ref[1],
                 'Diagnostic differs from accepted ordered Identity outputs')
        actual=pb.engine.audit(path/'server.log','aero')
        pb.check(actual['active'] and all(actual[k]==row[k] for k in export.CHECKS+('migration_outcome',)) and
                 not row['staging_skips'] and row['issued_pairs']==row['committed_pairs'] and row['issued_plans']==row['commits'],
                 'Incomplete diagnostic live migration evidence')
        extra.audit_ranks(path/'server.log',row)
        startup=production.post_kv(path,True)
        gates={}; kv={}; issued_before=0
        for line in (path/'server.log').open(errors='replace'):
            rank=pb.engine._RANK.search(line)
            if rank is None:
                continue
            r=int(rank[1])
            if value:=capacity.KV.search(line):
                pb.check(r not in kv,'Duplicate rank KV allocation')
                kv[r]=int(value[1])
            if match:=GATE.search(line):
                if r in gates or (match[1],match[2])!=(LAYOUT_SHA,args.mode):
                    raise ValueError('Unexpected Book start gate')
                gates[r]=dict(rank=r,weights_sha256=match[3],hash_gate_ms=float(match[4]),layout_sha256=match[1])
            if pb.engine._ISSUE.search(line) and r not in gates:
                issued_before+=1
        pb.check(set(gates)==set(kv)==set(range(8)) and len(set(kv.values()))==1 and not issued_before and marker.exists(), 'No complete drained Book-start gate')
        if renewed:
            pb.check(set(kv.values()) == {args.kv_target} and
                     run.read(folder/'preclient-kv.json')['tokens'] == [args.kv_target]*8,
                     'Startup and final KV evidence differ')
        weights=run.read(expected_weights)
        pb.check(weights==[[r,gates[r]['weights_sha256']] for r in range(8)],'Starting weights disagree with frozen reference')
        pb.check((args.mode=='freeze' and row['commits']==0) or (args.mode=='adapt' and row['commits']>0), 'No meaningful frozen/adaptive contrast')
        if args.mode=='adapt':
            previous=run.read(parent/'checked.json')
            pb.check(previous['manifest']==manifest['config'] and previous['startup_kv']==[kv[r] for r in range(8)],
                     'Diagnostic deployment differs')
        spans=[]
        for domain, cohort in (('full',events),('prover',events[:4096]),('book',events[4096:])):
            span=row['duration_s'] if domain=='full' else max(e[1] for e in cohort)-min(e[0] for e in cohort)
            ttft=sorted(e[2] for e in cohort)
            spans.append(dict(mode=args.mode,domain=domain,requests=len(cohort),matches=len(cohort),duration_s=span,req_s=len(cohort)/span,
                               mean_ttft_ms=statistics.mean(ttft),p90_ttft_ms=ttft[(9*len(ttft)+9)//10-1],commits=row['commits'],committed_pairs=row['committed_pairs']))
        # The actual boundary digest time is part of the measured end-to-end
        # interval and is explicitly reported; no adjusted throughput is used.
        args.out.mkdir(parents=True,exist_ok=False)
        pb.save(args.out/'summary.csv',list(spans[0]),spans)
        if renewed:
            progress = book_progress(events)
            pb.save(args.out/'book_completion.csv',list(progress[0]),progress)
        for r in gates:
            gates[r]['kv_pool_tokens']=kv[r]
        pb.save(args.out/'boundary.csv',list(gates[0]),[gates[r] for r in range(8)])
        pb.save(args.out/'post_kv_startup.csv',list(startup[0]),startup)
        if early_ack is not None:
            client_gate=dict(mode=args.mode,prover_last_completion_s=max(e[1] for e in events[:4096]),
                gate_start_s=early_ack['gate_start_s'],gate_ack_s=early_ack['gate_ack_s'],polls=early_ack['polls'],
                book_first_send_s=min(e[0] for e in events[4096:]),book_last_completion_s=max(e[1] for e in events[4096:]),rank_count=8)
            pb.save(args.out/'client_gate.csv',list(client_gate),[client_gate])
        (args.out/'provenance.md').write_text('Isolated C128 two-domain mechanism diagnostic. Both processes start with the same historical-profile no-replica permutation, independently load identical checkpoint and run the same actual post-KV startup SUM. No migration before the drained Prover boundary. Every EP rank verifies reset scheduler and sampling state, no pending migration or IPC cache, and hashes all live routed FP8 weight and inverse-scale bytes. Adaptive arm is admitted only if the eight actual digests match the freeze reference. Both Book schedulers evaluate and plan; freeze suppresses issuance. Full timing includes boundary readback. The Book interval starts at the first client submission for that phase. This is a mechanism diagnostic with a common deliberate boundary gate. All ordered outputs match accepted Identity. Private route records remain on the node.\n')
        if args.early:
            with (args.out/'provenance.md').open('a') as f:
                f.write('\nEarly-gate protocol: after all Prover HTTP responses complete, the client calls the existing non-generation server_info control RPC, waits for eight all-idle and gate-ready rank responses, then submits the first Book request. Full client timing includes the actual RPC; Book duration uses measured first Book submission through last completion. The client_gate.csv verifies temporal order. No virtual generation request is used.\n')
        run.write(folder/'checked.json',dict(manifest=manifest['config'],startup_kv=[kv[r] for r in range(8)],gates=gates,spans=spans,early_ack=early_ack))
        run.event(folder,'checked',trial=job.key,mode=args.mode,matched=8192,commits=row['commits'],pairs=row['committed_pairs'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code',type=Path,required=True); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--preflight',type=Path,required=True); p.add_argument('--until',required=True); p.add_argument('--confirmed',action='store_true',required=True)
    p.add_argument('--layout',type=Path,required=True);p.add_argument('--mode',choices=('freeze','adapt'),required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--port',type=int,default=31080);p.add_argument('--early',action='store_true')
    p.add_argument('--renewed-work',type=Path,help='New private output root for the renewed allocation. Acquires both original locks.')
    p.add_argument('--kv-target',type=int,default=990272)
    os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143));main(p.parse_args())
