"""Live common-prebalance tolerance screen with an independent Identity reference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

import engine
import export
import models
import run
from qwen_local083_modes import save

ARMS = ('identity','0','1','2')
PROOF = """
        import hashlib as _local083_hash
        import json as _local083_json
        from pathlib import Path as _local083_path
        _local083_table = get_global_expert_location_metadata()
        _local083_map = _local083_table.physical_to_logical_map_cpu.tolist()
        _local083_expected = ([list(range(128)) for _ in range(94)]
                              if self.server_args.init_expert_location == 'trivial'
                              else _local083_json.loads(_local083_path(self.server_args.init_expert_location).read_text())['physical_to_logical_map'])
        if _local083_map != _local083_expected or _local083_table.physical_to_logical_map.cpu().tolist() != _local083_expected:
            raise ValueError('LOCAL083 initial expert map differs')
        logger.info('[B300-LOCAL083] initial map verified rank=%d sha=%s', self.moe_ep_rank,
                    _local083_hash.sha256(_local083_json.dumps(_local083_map,separators=(',',':')).encode()).hexdigest())
"""
PLAN_PROOF = '''
                import hashlib as _local083_hash
                logger.info("[B300-LOCAL083-PLAN] window=%d plan=%s start=%s final=%s",
                            self.window_count,
                            _local083_hash.sha256(repr(plan.swaps).encode()).hexdigest(),
                            _local083_hash.sha256(mapping.tobytes()).hexdigest(),
                            _local083_hash.sha256(plan.placement.tobytes()).hexdigest())
'''
PLAN = re.compile(r'\[B300-LOCAL083-PLAN\] window=(\d+) plan=([a-f0-9]{64}) start=([a-f0-9]{64}) final=([a-f0-9]{64})')
STOP = re.compile(r'\[B300-NEAR-STOP\] window=(\d+) tolerance=(\d+) reason=(\w+) residual_eligible=(\d+) steps=(\d+)')


def prepare(private):
    strict = run.read(private/'q235.near.strict.json')
    package = Path(strict['active_sglang'])
    if strict['status']!='passed' or not strict['strict'] or any(run.sha(package/k)!=v for k,v in strict['source_sha256'].items()):
        raise ValueError('Pinned near runtime differs from strict preflight')
    target = private/'local083-tolerance-runtime'
    if not target.exists():
        shutil.copytree(package.parent.parent, target, symlinks=True, copy_function=os.link, ignore=shutil.ignore_patterns('__pycache__'))
        runner = target/'python/sglang/srt/model_executor/model_runner.py'
        text = runner.read_text()
        anchor='        self.load_model()\n'
        if text.count(anchor)!=1:
            raise ValueError('Initial map hook anchor changed')
        text=text.replace(anchor,anchor+PROOF)
        compile(text,str(runner),'exec')
        tmp=runner.with_suffix('.local083-new')
        tmp.write_text(text)
        tmp.replace(runner)
    runner=target/'python/sglang/srt/model_executor/model_runner.py'
    if PROOF not in runner.read_text():
        raise ValueError('Initial map proof missing')
    controller=target/'python/sglang/srt/managers/pb_oeplb/controller.py'
    text=controller.read_text()
    if PLAN_PROOF not in text:
        anchor='self.window_count,self.cfg.stop_tolerance,plan.stop_reason,plan.residual_eligible,plan.steps)\n'
        if text.count(anchor)!=1:
            raise ValueError('Plan proof anchor changed')
        text=text.replace(anchor,anchor+PLAN_PROOF)
        compile(text,str(controller),'exec')
        tmp=controller.with_suffix('.local083-new')
        tmp.write_text(text)
        tmp.replace(controller)
    hashes={k:run.sha(target/'python/sglang'/k) for k in strict['source_sha256']}
    if any(v!=strict['source_sha256'][k] for k,v in hashes.items() if k not in ('srt/model_executor/model_runner.py','srt/managers/pb_oeplb/controller.py')):
        raise ValueError('Unexpected runtime drift')
    manifest=target/'local083-source.json'
    if not manifest.exists():
        run.write(manifest,hashes)
    elif run.read(manifest)!=hashes:
        raise ValueError('Prepared runtime changed')
    return target, strict, hashes


def execute(args):
    private=args.private
    target, strict, hashes=prepare(private)
    previous=run.read(private/'q235-near-threshold-identity-01/manifest.json')
    args.model=Path(previous['config']['model'])
    if models.check_model(args.model,'q235')!=strict['model']:
        raise ValueError('Pinned model changed')
    frozen=private/'q235-local083-prebalance-01'
    choice=run.read(frozen/'choice.json')
    initial=frozen/'initial.json'
    if run.sha(initial)!=choice['initial_sha256']:
        raise ValueError('Frozen initial map changed')
    end=run.deadline(args.until)
    if end-run.time.time()<8100:
        raise ValueError('Startup cutoff')
    folder=private/f'q235-local083-tolerance-{args.arm}-01'
    folder.mkdir()
    method='identity' if args.arm=='identity' else 'aero'
    job=run.Trial('prefill',8,choice['requests'],choice['measurement_length'],1,choice['measurement_concurrency'],1,'prover',method)
    source=private/'q235-near-input-01'/job.stream
    if run.sha(source)!=source.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen input changed')
    (folder/'inputs').mkdir()
    for suffix in ('.jsonl','.sha256','.metadata.json'):
        src=source.with_suffix(suffix)
        os.link(src,folder/'inputs'/src.name)
    os.environ.update(PYTHONPATH=str(target/'python'),PYTHONDONTWRITEBYTECODE='1',
                      AERO_NEAR_CAPTURE='0',AERO_STOP_TOLERANCE='1' if method=='identity' else args.arm,
                      AERO_PROFILE_MIGRATION='1',AERO_VERIFY_MIGRATION_BYTES='0')
    driver_code=subprocess.check_output(['git','log','-1','--format=%H','--','B300/qwen_local083_tolerance.py'],text=True).strip()
    manifest=dict(created=run.utc(),end=end,code_sha=driver_code,config=previous['config'],
                  original_runtime_code_sha=previous['code_sha'],source_sha256=hashes,initial_sha256=choice['initial_sha256'])
    run.write(folder/'manifest.json',manifest)
    original=run.command

    def command(job, model, port):
        kind, argv, env=original(job,model,port)
        argv.extend(('--max-total-tokens','990336'))
        if method=='aero':
            argv[argv.index('--pb-oeplb-min-swap-ops')+1]='1'
            argv.extend(('--init-expert-location',str(initial)))
        return kind,argv,env

    run.command=command
    run.event(folder,'starting',trial=job.key,arm=args.arm)
    try:
        run.run_one(args,folder,job,manifest)
    except BaseException as exc:
        run.event(folder,'failed',trial=job.key,error=type(exc).__name__)
        raise
    finally:
        run.command=original


def report(args):
    private=args.private
    folder=private/f'q235-local083-tolerance-{args.arm}-01'
    args.out.mkdir(parents=True,exist_ok=False)
    done=list((folder/'runs').glob('*/done.json'))
    if len(done)!=1:
        status=run.read(folder/'status.json') if (folder/'status.json').exists() else {}
        (args.out/'provenance.md').write_text(f'No complete marker for {args.arm}; real status {status.get("action","preflight_failed")}, {status.get("error","unknown")}. Private failure retained.\n')
        return
    path=done[0].parent
    record=export.read_run(done[0])
    row=record[0]
    logs=(path/'server.log').read_text(errors='replace').splitlines()
    expected=None
    ranks=[]
    frozen=private/'q235-local083-prebalance-01'
    initial=run.read(frozen/'initial.json')['physical_to_logical_map'] if args.arm!='identity' else [list(range(128)) for _ in range(94)]
    sha=hashlib.sha256(json.dumps(initial,separators=(',',':')).encode()).hexdigest()
    for rank in range(8):
        lines=[line for line in logs if f' EP{rank}]' in line]
        if sum(f'[B300-LOCAL083] initial map verified rank={rank} sha={sha}' in line for line in lines)!=1:
            raise ValueError('Initial map proof incomplete')
        kv=[int(m[1]) for line in lines if (m:=re.search(r'KV Cache is allocated\. #tokens: (\d+)',line))]
        if len(kv)!=1:
            raise ValueError('Missing actual KV capacity')
        issues=[(int(m[1]),int(m[2])) for line in lines if (m:=engine._ISSUE.search(line))]
        commits=[(int(m[1]),int(m[3])) for line in lines if (m:=engine._COMMIT.search(line))]
        if commits!=[(n,sum(p[1] for p in issues[:i+1])) for i,(_,n) in enumerate(issues)] or (expected is not None and issues!=expected):
            raise ValueError('Rank commit evidence differs')
        expected=issues
        if args.arm!='identity' and (not any(f'[B300-NEAR-CONFIG] tolerance={args.arm} capture=0' in line for line in lines)
            or not any('budget=300 min_swaps=1' in line for line in lines) or not any('qwen audit passed' in line for line in lines)):
            raise ValueError('Tolerance, acceptance or live weights unverified')
        ranks.append(dict(rank=rank,kv_tokens=kv[0],initial_map_sha256=sha,commits=len(commits),pairs=sum(n for _,n in issues)))
    if len({r['kv_tokens'] for r in ranks})!=1 or len(expected)!=row['commits'] or sum(n for _,n in expected)!=row['committed_pairs']:
        raise ValueError('Rank evidence incomplete')
    stops=[dict(zip(('window','tolerance','reason','residual_eligible','steps'),m.groups())) for line in logs if ' EP0]' in line and (m:=STOP.search(line))]
    if args.arm!='identity' and (len(stops)!=row['searches'] or any(s['tolerance']!=args.arm for s in stops)):
        raise ValueError('Reported stops differ from actual planner execution')
    plans=[dict(zip(('window','plan_sha256','start_sha256','final_sha256'),m.groups())) for line in logs if ' EP0]' in line and (m:=PLAN.search(line))]
    if len(plans)!=len(stops) or [p['window'] for p in plans]!=[s['window'] for s in stops]:
        raise ValueError('Missing actual ordered plan evidence')
    save(args.out/'plans.csv',plans)
    times=sorted(json.loads(line)['ttft_ms'] for line in (path/'requests.jsonl').open())
    reference=export.read_run(next((private/'q235-local083-tolerance-identity-01/runs').glob('*/done.json')))
    pair=export.compare(record,reference)
    stats=dict(row,arm=args.arm,initial_map_sha256=sha,kv_tokens=ranks[0]['kv_tokens'],
               matching_identity=pair['matching_requests'],p90_ttft_ms=times[math.ceil(.9*len(times))-1],
               threshold_stops=sum(s['reason']=='threshold' for s in stops),
               budget_stops=sum(s['reason']=='budget' for s in stops),
               no_candidate_stops=sum(s['reason']=='no_candidate' for s in stops))
    save(args.out/'summary.csv',[stats]);save(args.out/'pairs.csv',[pair]);save(args.out/'rank-evidence.csv',ranks)
    save(args.out/'stops.csv',stops)
    save(args.out/'windows.csv',[dict(zip(export.WINDOW_FIELDS,r)) for r in export.window_rows(path,row)])
    (args.out/'provenance.md').write_text('Actual Qwen independent 1024-request 128/1 C8 stream. All three thresholds have the same independent historical prebalance, 300-step budget, one-pair acceptance, schedule, runtime and explicit KV cap. Identity uses actual trivial placement. All eight initial-map and actual commit records checked. Natural output differences and throughput retained. CPU screen does not guarantee live divergence; actual window evidence retained. Raw logs and requests remain private.\n')
    print(json.dumps({k:stats[k] for k in ('arm','requests','requests_per_s','sampled_forwards','searches','commits','committed_pairs','kv_tokens','matching_identity')}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run','report'))
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--until',default='2026-12-24T03:08:21Z')
    p.add_argument('--port',type=int,default=31080)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if a.action=='prepare':
        prepare(a.private)
    elif a.action=='run':
        execute(a)
    else:
        report(a)


if __name__=='__main__':
    main()
