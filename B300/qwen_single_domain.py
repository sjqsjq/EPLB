"""Independent 4096-request deployment of one frozen domain, with strict audits."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import tempfile
import time

METHODS = ('identity', 'aero', 'static', 'eplb', 'datafore', 'moetuner')
CALIBRATED = ('datafore', 'moetuner')
COUNT = 4096
CONCURRENCY = 256


def job_for(run, domain, method):
    return run.Trial('prefill', 8, COUNT, 1024, 1, CONCURRENCY, 1, domain, method)


def freeze(source, target, domain, client, run, workload, original):
    if run.sha(source) != source.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen dual-domain source checksum differs')
    jobs, spec = client.prepare(source)
    if (spec['scenario'], spec['count'], spec['workload_sha256']) != ('prover_book', 8192, original.REGROUPED):
        raise ValueError('Wrong source stream')
    ordered = [m['input_sha256'] for m, _ in jobs if m['domain'] == domain]
    del jobs
    if len(ordered) != COUNT:
        raise ValueError('Wrong source domain size')
    expected = workload.digest([[i, 0, domain, s, 1] for i, s in enumerate(ordered)])
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        if target.with_suffix('.sha256').exists() or target.with_suffix('.metadata.json').exists():
            raise FileExistsError('Incomplete frozen input; preserve it')
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            temp = Path(tmp)/target.name
            with source.open() as src, temp.open('xb') as out:
                index = 0
                for line in src:
                    row = json.loads(line)
                    if row['domain'] == domain:
                        row.update(index=index, phase=0, scenario=domain, count=COUNT)
                        out.write(workload.encode(row)+b'\n')
                        index += 1
            if client.prepare(temp)[1]['workload_sha256'] != expected:
                raise ValueError('Frozen input order changed')
            temp.rename(target)
        target.with_suffix('.sha256').write_text(run.sha(target))
        run.write(target.with_suffix('.metadata.json'), dict(source_workload_sha256=original.REGROUPED,
                  source_file_sha256=run.sha(source), domain=domain, count=COUNT, workload_sha256=expected))
    frozen, meta = client.prepare(target)
    if (run.sha(target) != target.with_suffix('.sha256').read_text().strip() or
        meta['workload_sha256'] != expected or [m['input_sha256'] for m, _ in frozen] != ordered):
        raise ValueError('Existing independent stream changed')
    return ordered, expected


def audit(path, ordered, expected, domain, method, redundant, modules):
    run, export, pb, capacity, variant, production, control = modules
    record = export.read_run(path/'done.json'); row = record[0]
    if (row['model_id'],row['suite'],row['scenario'],row['method'],row['ep'],row['requests'],
        row['input_len'],row['output_len'],row['concurrency'],row['probes'],row['block'],row['workload_sha256']) != (
        'q235','prefill',domain,method,8,COUNT,1024,1,CONCURRENCY,0,1,expected):
        raise ValueError('Unexpected independent deployment')
    actual = pb.engine.audit(path/'server.log', 'static' if method in CALIBRATED else method)
    if not actual['active'] or any(actual[k] != row[k] for k in export.CHECKS+('migration_outcome',)):
        raise ValueError('Missing requested backend evidence')
    log = (path/'server.log').read_text(errors='replace').splitlines()
    kv, updates = {}, {r:0 for r in range(8)}
    for line in log:
        if rank := capacity.RANK.search(line):
            r = int(rank[1])
            if value := capacity.KV.search(line):
                if r in kv:
                    raise ValueError('Duplicate rank KV record')
                kv[r] = int(value[1])
            updates[r] += int('[EPLBManager] rebalance end' in line)
    if set(kv) != set(range(8)) or len(set(kv.values())) != 1:
        raise ValueError('Incomplete KV rank records')
    if method in ('static','eplb'):
        control.verify_control(path, method+str(redundant), row)
    if method in CALIBRATED:
        from qwen_extra_report import audit_static_layout
        proof=audit_static_layout(path.parent.parent,path/'server.log')
        if proof['calibration']!='q235-calibration-01':
            raise ValueError('Wrong independent calibration')
    if method == 'eplb' and (not row['eplb_updates'] or len(set(updates.values())) != 1 or updates[0] != row['eplb_updates']):
        raise ValueError('Incomplete actual native rank updates')
    events = []
    with (path/'requests.jsonl').open() as source:
        for i, line in enumerate(source):
            item = json.loads(line)
            if (item['index'],item['phase'],item['domain'],item['input_tokens'],item['output_tokens'],item['input_sha256']) != (
                i,0,domain,1024,1,ordered[i]):
                raise ValueError('Wrong frozen independent input or result')
            a,b,t = (export.number(item[k]) for k in ('start_s','end_s','ttft_ms'))
            if not a < b <= row['duration_s']+1e-6 or t > 1000*(b-a)+1e-5:
                raise ValueError('Inconsistent request timing')
            events.append((a,b,t,item['input_sha256']))
    if len(events)!=COUNT or any(a[0]>b[0] for a,b in zip(events,events[1:])):
        raise ValueError('Incomplete independent request stream')
    times = sorted(e[2] for e in events)
    if not math.isclose(row['mean_ttft_ms'],statistics.mean(times)) or not math.isclose(row['p95_ttft_ms'],times[math.ceil(.95*COUNT)-1]):
        raise ValueError('Inconsistent client summary')
    startup, phases, plans = [], [], []
    if method == 'aero':
        if (row['migration_outcome'] not in ('policy_noop','committed') or row['staging_skips'] or
            row['issued_pairs']!=row['committed_pairs'] or row['issued_plans']!=row['commits'] or row['FIXED'] or row['alignment']!=128):
            raise ValueError('Unverified AERO outcome')
        from qwen_extra_report import audit_ranks
        audit_ranks(path/'server.log',row)
        startup = production.post_kv(path,True)
        if row['commits']:
            phases, plans = variant.profile(path,row['commits'],True,pb.timeline(path,events,row))
    return record, events, dict(kv=kv, updates=updates, startup=startup, phases=phases, plans=plans)


def publish(out, item, reference, extra, events, domain, redundant, pb, export):
    row = item[0]
    pair = export.compare(item, reference)
    if pair['matching_requests'] != COUNT:
        raise ValueError('Independent-domain output differs from Identity')
    out.mkdir(parents=True,exist_ok=False)
    times = sorted(x[2] for x in events)
    stats = dict(arm=row['method'],domain=domain,code_sha=row['code_sha'],requests=COUNT,matching_outputs=COUNT,
                 req_s=row['requests_per_s'],mean_ttft_ms=row['mean_ttft_ms'],p90_ttft_ms=times[math.ceil(.9*COUNT)-1],
                 kv_tokens=min(extra['kv'].values()),redundant_experts=redundant,native_updates=row['eplb_updates'],
                 aero_commits=row['commits'],aero_pairs=row['committed_pairs'],migration_outcome=row['migration_outcome'])
    pb.save(out/'summary.csv',list(stats),[stats]); pb.save(out/'pairs.csv',export.PAIRS,[pair])
    ranks=[dict(rank=r,kv_tokens=extra['kv'][r],native_updates=extra['updates'][r]) for r in range(8)]
    pb.save(out/'kv_ranks.csv',list(ranks[0]),ranks)
    for name,key in (('post_kv_startup.csv','startup'),('profile.csv','phases'),('planning.csv','plans')):
        if extra[key]:
            pb.save(out/name,list(extra[key][0]),extra[key])
    (out/'provenance.md').write_text(f'Independent C256 {domain} {row["method"]} deployment. Cold service process for this arm; frozen corresponding 4096 ordered inputs from the original drained dual-domain workload, with no added inputs or repetitions. Exact same-domain Identity output comparison and live backend/capacity evidence passed. AERO uses the verified post-KV eight-row startup SUM; native policies retain their original startup. All throughput and latency use the independent client measurement. Source {row["code_sha"]}; workload {row["workload_sha256"]}. Redundant experts: {redundant}.\n'+('Independent calibrated static mapping proof passed on all eight ranks, using the same fixed calibration profile and base source as the dual-domain controls.\n' if row['method'] in CALIBRATED else ''))
    print(json.dumps(stats),flush=True)


def main(args):
    sys.path.insert(0,str(args.code/'B300'))
    import qwen_extended as extension
    import qwen_extended_variant as flags
    import qwen_prover_book_capacity as capacity
    import qwen_variant_report as variant
    import qwen_route_production_report as production
    import qwen_dual_supplement as control
    original = extension.original
    run,pb,export = extension.run,extension.pb,extension.export
    modules = run,export,pb,capacity,variant,production,control
    private=(args.root/'private').resolve()
    base=run.read(private/'q235-prefill-01/manifest.json')
    old=private/'q235-prover-book-01'
    end=extension.check_extension(args,base,run.read(old/'manifest.json'))
    paired=run.read(private/'q235-prover-book-256-ipc-round-late-prepare-8/manifest.json')
    args.model=Path(base['config']['model']); args.model_id='q235'; args.baselines='default'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    reference_folder=private/f'q235-independent-{args.domain}-256-post-kv'
    folder=reference_folder
    if args.method in CALIBRATED:
        folder=folder.with_name(folder.name+'-'+args.method)
        if args.kv_cap is not None:
            folder=folder.with_name(folder.name+'-matched-kv')
    if args.zero_replica:
        folder=folder.with_name(folder.name+'-zero')
    folder.mkdir(exist_ok=True)
    job=job_for(run,args.domain,args.method)
    ordered,expected=freeze(old/'inputs'/original.trial('identity').stream,folder/'inputs'/job.stream,args.domain,
                            original.client,run,original.workload,original)
    if args.prepare_only:
        print(args.domain,COUNT,expected); return
    if args.method=='aero':
        os.environ.update(flags.variant_flags('round-late-prepare-8'))
    redundant=16 if args.method in ('static','eplb') and not args.zero_replica else 0
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=run.session(args,folder)
        if (manifest['code_sha'],manifest['config'],manifest['end']) != (paired['code_sha'],paired['config'],paired['end']):
            raise ValueError('Independent process differs from pinned production deployment')
        path=folder/'runs'/job.key
        if not (path/'done.json').exists():
            if path.exists() or end-time.time()<8100 or (folder/'STOP').exists():
                raise RuntimeError('Preserve incomplete trial or closeout reserve')
            if args.method!='identity':
                ref_folder=reference_folder
                if not (ref_folder/'runs'/job_for(run,args.domain,'identity').key/'done.json').exists():
                    raise RuntimeError('Independent Identity must finish first')
            command=run.command
            if args.zero_replica:
                def zero_control(trial,model,port):
                    kind,argv,env=command(trial,model,port)
                    index=argv.index('--ep-num-redundant-experts')+1
                    if argv[index]!='16':
                        raise ValueError('Unexpected redundancy')
                    argv[index]='0'
                    return kind,argv,env
                run.command=zero_control
            if args.method in CALIBRATED:
                from dataclasses import replace
                from qwen_extra import PROOF
                from patch_first_wave_trace import replace_once
                import shutil
                calibration=private/'q235-calibration-01';layout=calibration/(args.method+'.json')
                stats=run.read(layout.with_suffix('.stats.json'));mapping=run.read(layout)['physical_to_logical_map']
                if run.sha(layout)!=stats['sha256'] or len(mapping)!=94 or any(sorted(r)!=list(range(128)) for r in mapping):
                    raise ValueError('Bad independently calibrated layout')
                target=args.root/'runtime'/folder.name
                shutil.copytree(args.runtime/'sglang',target/'sglang',ignore=shutil.ignore_patterns('__pycache__'))
                runner=target/'sglang/srt/model_executor/model_runner.py'
                text=replace_once(runner.read_text(),'        self.load_model()','        self.load_model()'+PROOF)
                compile(text,str(runner),'exec');runner.write_text(text)
                run.write(folder/'static.json',dict(mapping=stats['sha256'],runner=run.sha(runner),calibration=calibration.name,profile_sha256=stats['profile_sha256'],requested_kv_cap=args.kv_cap))
                def calibrated_command(trial,model,port):
                    _,argv,env=command(replace(trial,method='identity'),model,port)
                    argv+=['--init-expert-location',str(layout)]
                    if args.kv_cap is not None:
                        argv+=['--max-total-tokens',str(args.kv_cap)]
                    env.update(PYTHONPATH=str(target)+os.pathsep+os.environ['PYTHONPATH'])
                    return 'static',argv,env
                run.command=calibrated_command
            try:
                run.event(folder,'starting',trial=job.key,concurrency=CONCURRENCY)
                run.run_one(args,folder,job,manifest)
            finally:
                run.command=command
        item,events,extra=audit(path,ordered,expected,args.domain,args.method,redundant,modules)
        ref_folder=reference_folder
        identity,_,_=audit(ref_folder/'runs'/job_for(run,args.domain,'identity').key,ordered,expected,args.domain,'identity',0,modules)
        if item[0]['code_sha']!=manifest['code_sha'] or item[1]!=identity[1]:
            raise ValueError('Incorrect source or independent output agreement')
        if args.out:
            publish(args.out,item,identity,extra,events,args.domain,redundant,pb,export)
            if args.kv_cap is not None:
                with (args.out/'provenance.md').open('a') as f:
                    f.write(f'\nExplicit requested max-total-tokens {args.kv_cap}, actual per-rank KV {min(extra["kv"].values())}. This correction is a separate real process; the initial automatic allocation remains archived.\n')
        if args.kv_cap is not None and any(v!=args.kv_cap for v in extra['kv'].values()):
            raise ValueError('Actual calibrated static KV does not match required capacity')
        run.event(folder,'checked',trial=job.key,matched=COUNT,requests=COUNT,req_s=item[0]['requests_per_s'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code',type=Path,required=True); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--preflight',type=Path,required=True); p.add_argument('--until',required=True); p.add_argument('--confirmed',action='store_true',required=True)
    p.add_argument('--domain',choices=('book','prover'),required=True); p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--port',type=int,default=31080); p.add_argument('--out',type=Path); p.add_argument('--prepare-only',action='store_true');p.add_argument('--runtime',type=Path);p.add_argument('--kv-cap',type=int)
    p.add_argument('--zero-replica',action='store_true'); args=p.parse_args()
    if args.kv_cap is not None and (args.method not in CALIBRATED or args.kv_cap<=0):
        p.error('KV cap is an explicit positive calibrated-static correction')
    if args.method in CALIBRATED and not args.runtime:
        p.error('Calibrated static controls require the pinned runtime')
    if args.zero_replica and args.method!='static':
        p.error('Only independent static +0 is the authorized backup')
    os.umask(0o077); signal.signal(signal.SIGTERM,lambda *_:sys.exit(143)); main(args)
