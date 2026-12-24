"""Independent 4096-token Book calibration/screen, before same-map live thresholds."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import numpy as np
import client
import engine
import run
import qwen_local083_tolerance as previous
from qwen_local083_tolerance import PLAN, STOP, prepare as prepare_runtime
import math
import re
import models
import export
from qwen_local083_modes import save


def prepare(private):
    root=private/'q235-local084-tolerance-inputs';root.mkdir(exist_ok=False)
    frozen=run.read(private/'q235-local084-frozen/manifest.json')
    excluded={r['input_sha256'] for shard in frozen['shards'] for r in shard['requests']}
    source=next((private/'q235-prover-book-long-4096/inputs').glob('*.jsonl'))
    if run.sha(source)!=source.with_suffix('.sha256').read_text().strip():raise ValueError('Frozen source changed')
    rows=[]
    for row in map(json.loads,source.open()):
        if row['domain']!='book' or 4160<=row['index']<4172 or row['input_sha256'] in excluded:continue
        excluded.add(row['input_sha256']);rows.append(row)
        if len(rows)==1536:break
    if len(rows)!=1536:raise ValueError('Insufficient independent 4096 inputs')
    for count,selected in ((512,rows[:512]),(1024,rows[512:])):
        dest=root/f'book-{count}-4096-1.jsonl'
        with dest.open('x') as fp:
            for index,row in enumerate(selected):
                row.update(scenario='book',count=count,index=index,phase=0)
                print(json.dumps(row,separators=(',',':')),file=fp)
        dest.with_suffix('.sha256').write_text(run.sha(dest))
        _,meta=client.prepare(dest);run.write(dest.with_suffix('.metadata.json'),meta)
    print('Frozen 512 screen and 1024 separate measurement inputs, disjoint from each other and LOCAL-081/084 Book4096 cohorts')


def screen(a):
    private=a.private;root=private/'q235-local084-tolerance-screen-4096';root.mkdir(exist_ok=False)
    windows=root/'windows';windows.mkdir()
    target,strict,hashes=previous.prepare(private)
    model=Path(run.read(private/'q235-near-threshold-identity-01/manifest.json')['config']['model'])
    end=run.deadline(a.until)
    if end-run.time.time()<a.min_start_seconds or shutil.disk_usage(private).free<1024**3:raise RuntimeError('Startup or disk budget')
    source=private/'q235-local084-tolerance-inputs/book-512-4096-1.jsonl'
    if run.sha(source)!=source.with_suffix('.sha256').read_text().strip():raise ValueError('Frozen screen changed')
    jobs,_=client.prepare(source)
    trial=run.Trial('prefill',8,512,4096,1,8,1,'book','aero')
    _,cmd,env=run.command(trial,model,a.port)
    cmd.extend(('--max-total-tokens','950272','--chunked-prefill-size','32768'))
    env.update(PYTHONPATH=str(target/'python'),AERO_NEAR_CAPTURE='1',AERO_STOP_TOLERANCE='1',B300_NEAR_WINDOWS=str(windows))
    url=f'http://127.0.0.1:{a.port}';log=root/'server.log';run.write(root/'launch.json',dict(argv=cmd,overrides=env));run.event(root,'starting')
    with log.open('wb') as fp:
        proc=subprocess.Popen(cmd,env={**os.environ,**env},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,model,log,min(end-a.archive_reserve_seconds,run.time.time()+480))
            run.event(root,'collecting',pid=proc.pid)
            rows,_=asyncio.run(client.measure(url+'/generate',jobs,8,1,600))
            with (root/'requests.jsonl').open('w') as fp2:
                for row in rows:print(json.dumps(row),file=fp2)
            audit=engine.audit(log,'aero')
            if len(rows)!=512 or any('error' in r or r.get('output_tokens')!=1 for r in rows) or not audit['active'] or audit['commits']:
                raise ValueError('Incomplete actual capture or nonidentity map')
            logs=log.read_text(errors='replace').splitlines()
            chunks=re.findall(r'chunked_prefill_size=(\d+)', '\n'.join(logs))
            if not chunks or set(map(int,chunks))!={4096}:
                raise ValueError('Actual 4096 chunk not verified')
            for rank in range(8):
                rank_logs=[line for line in logs if f' EP{rank}]' in line]
                if not any('[B300-NEAR-CONFIG] tolerance=1 capture=1' in line for line in rank_logs):
                    raise ValueError('Missing actual rank capture config')
            run.write(root/'audit.json',audit)
        finally:run.stop(proc)
    run.event(root,'done',windows=len(list(windows.glob('*.npz'))))


def screen_report(a):
    private=a.private;root=private/'q235-local084-tolerance-screen-4096';out=a.out;out.mkdir(parents=True,exist_ok=False)
    status=run.read(root/'status.json') if (root/'status.json').exists() else {}
    if status.get('action')!='done':
        (out/'provenance.md').write_text('Actual 4096 capture incomplete; no formal tolerance arm authorized by this gate. Private logs retained.\n')
        print(json.dumps(dict(actual_complete=False,gate=False)));return
    sys.path.insert(0,str(private/'local083-tolerance-runtime/python'))
    from sglang.srt.managers.pb_oeplb.paper_planner import build_swap_plan
    # These maps were generated only from the earlier 256-token history or separate calibration.
    maps={name:np.array(run.read(p)['physical_to_logical_map']) for name,p in (
        ('historical-prebalance',private/'q235-local083-prebalance-01/initial.json'),
        ('datafore',private/'q235-calibration-01/datafore.json'),('moetuner',private/'q235-calibration-01/moetuner.json'))}
    rows=[];scores=[]
    for name,mapping in maps.items():
        if mapping.shape!=(94,128) or not np.all(np.sort(mapping,axis=1)==np.arange(128)):raise ValueError('Invalid historical map')
        full=any_sep=0
        for file in sorted((root/'windows').glob('*.npz')):
            with np.load(file,allow_pickle=False) as w:
                if not np.all(w['mapping']==np.arange(128)) or w['padded'].shape!=(94,128):raise ValueError('Not actual Identity 94-layer capture')
                plans=[build_swap_plan(np.take_along_axis(w['padded'],mapping,axis=1),mapping,8,w['blocks'],300,t) for t in range(3)]
                order=[hashlib.sha256(repr(p.swaps).encode()).hexdigest() for p in plans]
                final=[hashlib.sha256(p.placement.tobytes()).hexdigest() for p in plans]
                separated=len(set(order))==len(set(final))==3
                full+=separated;any_sep+=len(set(order))>1 and len(set(final))>1
                for t,p in enumerate(plans):rows.append(dict(mapping=name,window=int(file.stem),tolerance=t,steps=p.steps,checks=p.checks,pairs=len(p.swaps),stop_reason=p.stop_reason,distinct_plans=len(set(order)),distinct_layouts=len(set(final)),plan_sha=order[t],map_sha=final[t]))
        scores.append(dict(mapping=name,full=full,any=any_sep,windows=sum(r['mapping']==name and r['tolerance']==0 for r in rows)))
    save(out/'windows.csv',rows);save(out/'scores.csv',scores)
    best=max(scores,key=lambda r:(r['full'],r['any']))
    gate=bool(best['full'] or (a.allow_partial_split and best['any']))
    run.write(out/'summary.json',dict(actual_complete=True,gate=gate,selected=best))
    if gate:
        frozen=private/'q235-local084-tolerance-frozen';frozen.mkdir(exist_ok=True)
        initial=frozen/'initial.json'
        expected_map=dict(physical_to_logical_map=maps[best['mapping']].tolist())
        if initial.exists():
            if run.read(initial)!=expected_map:
                raise ValueError('Frozen selected map changed')
        else:
            run.write(initial,expected_map)
        chosen_rows=[r for r in rows if r['mapping']==best['mapping']]
        by_tolerance={t:{r['window']:r for r in chosen_rows if r['tolerance']==t} for t in range(3)}
        def different(left,right):
            return any(r['plan_sha']!=by_tolerance[right][w]['plan_sha'] and r['map_sha']!=by_tolerance[right][w]['map_sha'] for w,r in by_tolerance[left].items())
        representatives=[0,1,2] if all(different(i,j) for i,j in ((0,1),(0,2),(1,2))) else next([i,j] for i,j in ((0,1),(0,2),(1,2)) if different(i,j))
        run.write(frozen/'choice.json',dict(initial_sha256=run.sha(initial),requests=1024,measurement_length=4096,measurement_concurrency=8,domain='book',chunked_prefill_size=32768,kv_cap=950272,representative_tolerances=representatives))
    (out/'provenance.md').write_text('Actual 512 independent Book4096/1 C8 route capture under Identity placement; 1024 different exact Book4096 inputs frozen for prospective service. All tested maps generated only from previous historical 256-token or separate independent calibration records. Selection uses real screen plan divergence, no timings, no measurement stream fit. Formal candidates must have a real common window with different ordered plans and final maps under the 300-step budget.\n')
    print(json.dumps(dict(actual_complete=True,gate=gate,selected=best)),flush=True)


def execute_threshold(args):
    private=args.private
    target, strict, hashes=prepare_runtime(private)
    previous=run.read(private/'q235-near-threshold-identity-01/manifest.json')
    args.model=Path(previous['config']['model'])
    if models.check_model(args.model,'q235')!=strict['model']:
        raise ValueError('Pinned model changed')
    frozen=getattr(args,'frozen',None) or private/'q235-local083-prebalance-01'
    choice=run.read(frozen/'choice.json')
    initial=frozen/'initial.json'
    if run.sha(initial)!=choice['initial_sha256']:
        raise ValueError('Frozen initial map changed')
    end=run.deadline(args.until)
    if end-run.time.time()<args.min_start_seconds or shutil.disk_usage(private).free<1024**3:
        raise ValueError('Startup or disk cutoff')
    folder=private/f'{getattr(args,"session_prefix","q235-local083-tolerance")}-{args.arm}-01'
    folder.mkdir()
    method='identity' if args.arm=='identity' else 'aero'
    job=run.Trial('prefill',8,choice['requests'],choice['measurement_length'],1,choice['measurement_concurrency'],1,choice.get('domain','prover'),method)
    source=(getattr(args,'input_root',None) or private/'q235-near-input-01')/job.stream
    if run.sha(source)!=source.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen input changed')
    (folder/'inputs').mkdir()
    for suffix in ('.jsonl','.sha256','.metadata.json'):
        src=source.with_suffix(suffix)
        os.link(src,folder/'inputs'/src.name)
    os.environ.update(PYTHONPATH=str(target/'python'),PYTHONDONTWRITEBYTECODE='1',
                      AERO_NEAR_CAPTURE='0',AERO_STOP_TOLERANCE='1' if method=='identity' else args.arm,
                      AERO_PROFILE_MIGRATION='1',AERO_VERIFY_MIGRATION_BYTES='0')
    driver_code=subprocess.check_output(['git','log','-1','--format=%H','--','B300/qwen_local084_threshold.py'],text=True).strip()
    manifest=dict(created=run.utc(),end=end,code_sha=driver_code,config=previous['config'],kv_cap=950272,
                  original_runtime_code_sha=previous['code_sha'],source_sha256=hashes,initial_sha256=choice['initial_sha256'])
    run.write(folder/'manifest.json',manifest)
    original=run.command

    def command(job, model, port):
        kind, argv, env=original(job,model,port)
        argv.extend(('--max-total-tokens','950272'))
        if choice.get('chunked_prefill_size'):
            argv.extend(('--chunked-prefill-size',str(choice['chunked_prefill_size'])))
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


def report_threshold(args):
    private=args.private
    folder=private/f'{getattr(args,"session_prefix","q235-local083-tolerance")}-{args.arm}-01'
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
    chunks=re.findall(r'chunked_prefill_size=(\d+)', '\n'.join(logs))
    if not chunks or set(map(int,chunks))!={4096}:
        raise ValueError('Actual full 4096 prefill chunk unverified')
    expected=None
    ranks=[]
    frozen=getattr(args,'frozen',None) or private/'q235-local083-prebalance-01'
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
    reference=export.read_run(next((private/f'{getattr(args,"session_prefix","q235-local083-tolerance")}-identity-01/runs').glob('*/done.json')))
    pair=export.compare(record,reference)
    stats=dict(row,arm=args.arm,initial_map_sha256=sha,kv_tokens=ranks[0]['kv_tokens'],
               matching_identity=pair['matching_requests'],p90_ttft_ms=times[math.ceil(.9*len(times))-1],
               threshold_stops=sum(s['reason']=='threshold' for s in stops),
               budget_stops=sum(s['reason']=='budget' for s in stops),
               no_candidate_stops=sum(s['reason']=='no_candidate' for s in stops))
    save(args.out/'summary.csv',[stats]);save(args.out/'pairs.csv',[pair]);save(args.out/'rank-evidence.csv',ranks)
    save(args.out/'stops.csv',stops)
    save(args.out/'windows.csv',[dict(zip(export.WINDOW_FIELDS,r)) for r in export.window_rows(path,row)])
    (args.out/'provenance.md').write_text(f'Actual Qwen independent {row["requests"]}-request {row.get("input_len","frozen")}/1 stream. All three thresholds have the same independent historical prebalance, 300-step budget, one-pair acceptance, schedule, runtime and explicit KV cap. Identity uses actual trivial placement. All eight initial-map and actual commit records checked. Natural output differences and throughput retained. CPU screen does not guarantee live divergence; actual window evidence retained. Raw logs and requests remain private.\n')
    print(json.dumps({k:stats[k] for k in ('arm','requests','requests_per_s','sampled_forwards','searches','commits','committed_pairs','kv_tokens','matching_identity')}),flush=True)



def configure(a):
    a.arm=a.mode;a.session_prefix='q235-local084-tolerance-4096'
    a.frozen=a.private/'q235-local084-tolerance-frozen';a.input_root=a.private/'q235-local084-tolerance-inputs'
    return a


def execute(a):
    if a.mode=='screen':return screen(a)
    if not (a.private/'q235-local084-tolerance-frozen/choice.json').exists():
        print('Skipped: actual 4096 screen did not qualify three-way split',flush=True);return
    execute_threshold(configure(a))


def report(a):
    if a.mode=='screen':return screen_report(a)
    if not (a.private/'q235-local084-tolerance-frozen/choice.json').exists():
        a.out.mkdir(parents=True,exist_ok=False);(a.out/'provenance.md').write_text('Skipped by real independent 4096 three-way split gate; no GPU service or measured throughput.\n');print(json.dumps(dict(gate=False,actual_complete=False)));return
    report_threshold(configure(a))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','report'))
    parser.add_argument('--private',type=Path,required=True)
    parser.add_argument('--mode',choices=('screen','identity','0','1','2'),required=True)
    parser.add_argument('--until',default='2026-12-24T03:08:21Z')
    parser.add_argument('--port',type=int,default=31080)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--min-start-seconds',type=int,default=8100)
    parser.add_argument('--archive-reserve-seconds',type=int,default=2700)
    parser.add_argument('--allow-partial-split',action='store_true')
    args=parser.parse_args()
    if args.archive_reserve_seconds<900 or args.min_start_seconds<=args.archive_reserve_seconds:
        parser.error('Require at least 15 minutes of archive reserve and positive run budget')
    os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.action=='run':
        execute(args)
    else:
        report(args)


if __name__=='__main__':
    main()
