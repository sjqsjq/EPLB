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
import statistics
import sys
import time

LAYOUT_SHA = 'd97cf8976099b3446d56ead2e0819e89b7058072cc7a1aa9d18b6b1815339380'
GATE = re.compile(r'\[AERO-DIAG-BOOK-BOUNDARY\] layout_sha256=([a-f0-9]{64}) state=TRACK forward=0 sample_interval=1 pending=0 counts_zero=1 reference_empty=1 mode=(freeze|adapt) weight_sha256=([a-f0-9]{64}) hash_gate_ms=([\d.]+)')


def main(args):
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
    end=extension.check_extension(args,base,run.read(old/'manifest.json'))
    args.model=Path(base['config']['model']); args.model_id='q235'; args.baselines='default'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    layout=run.read(args.layout)['physical_to_logical_map']
    import numpy as np
    if (len(layout)!=94 or any(sorted(r)!=list(range(128)) for r in layout) or
        hashlib.sha256(np.asarray(layout,dtype=np.int64).tobytes()).hexdigest()!=LAYOUT_SHA):
        raise ValueError('Unexpected fixed historical no-replica layout')
    suffix='02' if args.early else '01'
    folder=private/f'q235-book-boundary-128-{args.mode}-{suffix}'
    folder.mkdir(exist_ok=True)
    extension.copy_stream(old,folder)
    parent=private/f'q235-book-boundary-128-freeze-{suffix}'
    expected_weights=parent/'boundary-weights.json'
    marker=folder/'boundary.marker'; routes=folder/'routes.jsonl'
    if args.mode=='adapt' and not (parent/'checked.json').exists():
        raise ValueError('Freeze must pass live gate and exact outputs before adapt')
    flags=variant.variant_flags('round-late-prepare-8')
    flags.update(AERO_DIAG_BOOK_MODE=args.mode,AERO_DIAG_BOUNDARY_FILE=str(marker),
                 AERO_DIAG_LAYOUT_SHA256=LAYOUT_SHA,AERO_DIAG_WEIGHT_FILE=str(expected_weights),AERO_DIAG_ROUTES_FILE=str(routes))
    if args.early:
        flags['AERO_DIAG_EARLY_GATE']='1'
        if args.mode=='adapt':
            previous=run.read(parent/'checked.json')['startup_kv']
            pb.check(len(previous)==8 and len(set(previous))==1,'Invalid frozen KV reference')
            flags['AERO_DIAG_EXPECTED_KV_TOKENS']=str(previous[0])
    os.environ.update(flags)
    job=replace(original.trial('aero'),suite='confirm')
    path=folder/'runs'/job.key
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=run.session(args,folder)
        if path.exists() or marker.exists() or routes.exists() or (args.mode=='freeze' and expected_weights.exists()):
            raise FileExistsError('Preserve earlier diagnostic arm')
        if end-time.time()<8100:
            raise RuntimeError('Closeout reserve')
        run.write(folder/'diagnostic.json',dict(mode=args.mode,layout_sha256=LAYOUT_SHA,flags=flags,
                 manifest_source=manifest['code_sha'],layout_file_sha256=run.sha(args.layout)))
        command=run.command
        def fixed_command(trial,model,port):
            kind,argv,env=command(trial,model,port)
            argv+=['--init-expert-location',str(args.layout)]
            return kind,argv,env
        try:
            run.command=fixed_command
            run.event(folder,'starting',trial=job.key,mode=args.mode)
            run.run_one(args,folder,job,manifest)
        finally:
            run.command=command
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
        for r in gates:
            gates[r]['kv_pool_tokens']=kv[r]
        pb.save(args.out/'boundary.csv',list(gates[0]),[gates[r] for r in range(8)])
        pb.save(args.out/'post_kv_startup.csv',list(startup[0]),startup)
        if early_ack is not None:
            client_gate=dict(mode=args.mode,prover_last_completion_s=max(e[1] for e in events[:4096]),
                gate_start_s=early_ack['gate_start_s'],gate_ack_s=early_ack['gate_ack_s'],polls=early_ack['polls'],
                book_first_send_s=min(e[0] for e in events[4096:]),book_last_completion_s=max(e[1] for e in events[4096:]),rank_count=8)
            pb.save(args.out/'client_gate.csv',list(client_gate),[client_gate])
        (args.out/'provenance.md').write_text('Isolated C128 two-domain mechanism diagnostic. Both processes start with the same historical-profile no-replica permutation, independently load identical checkpoint and run the same actual post-KV startup SUM. No migration before the drained Prover boundary. Every EP rank verifies reset scheduler and sampling state, no pending migration or IPC cache, and hashes all live routed FP8 weight and inverse-scale bytes. Adaptive arm is admitted only if the eight actual digests match the freeze reference. Both Book schedulers evaluate and plan; freeze suppresses issuance. Actual boundary readback time is included in the direct observed full and Book intervals and reported separately. This is a mechanism diagnostic with a common deliberate boundary gate. All ordered outputs match accepted Identity. Private route records remain on the node.\n')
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
    os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143));main(p.parse_args())
