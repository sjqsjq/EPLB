"""Same-runtime 1024/32 fixed/adaptive controls on frozen single and drained dual streams."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

import client
import engine
import export
import run
from qwen_local083_modes import setup, save


def path(private,domain,mode,length):
    if mode == 'adaptive32':
        return private/f'q235-local094-{domain}-{mode}-{length}'
    if mode == 'adaptive64':
        return private/f'q235-local093-{domain}-{mode}-{length}'
    return private/f'q235-local084-{domain}-{mode}-{length}'


def prepare(private):
    target=private/'q235-local084-controls-inputs'
    target.mkdir(exist_ok=True)
    dual=target/'prover_book-8192-1024-32.jsonl'
    if not dual.exists():
        with dual.open('x') as fp:
            for phase,domain in enumerate(('prover','book')):
                src=private/'q235-02/inputs'/f'{domain}-4096-1024-32.jsonl'
                if run.sha(src)!=src.with_suffix('.sha256').read_text().strip():
                    raise ValueError('Frozen source changed')
                for i,row in enumerate(map(json.loads,src.open())):
                    row.update(scenario='prover_book',count=8192,index=phase*4096+i,phase=phase)
                    print(json.dumps(row,separators=(',',':')),file=fp)
        dual.with_suffix('.sha256').write_text(run.sha(dual))
        _,meta=client.prepare(dual)
        run.write(dual.with_suffix('.metadata.json'),meta)
    if run.sha(dual)!=dual.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen dual input changed')
    print('Frozen 8192-request drained dual 1024/32; existing single streams reused')


def execute(a):
    strict,package,previous,model=setup(a.private)
    a.model=model
    end=run.deadline(a.until)
    if end-run.time.time()<a.min_start_seconds or shutil.disk_usage(a.private).free<1024**3:
        raise RuntimeError('Startup budget or disk')
    root=path(a.private,a.domain,a.mode,a.length)
    root.mkdir(exist_ok=False)
    count=8192 if a.domain=='prover_book' else 4096
    job=run.Trial('main',8,count,1024,32,128,1,a.domain,'aero' if a.mode in ('adaptive32','adaptive64') else a.mode)
    base=(a.private/'q235-local084-controls-inputs' if a.domain=='prover_book' else a.private/'q235-02/inputs')
    source=base/job.stream
    if run.sha(source)!=source.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen stream changed')
    (root/'inputs').mkdir()
    for suffix in ('.jsonl','.sha256','.metadata.json'):
        os.link(source.with_suffix(suffix),root/'inputs'/source.with_suffix(suffix).name)
    os.environ.update(PYTHONPATH=str(package.parent),PYTHONDONTWRITEBYTECODE='1',AERO_PREPARE_INDICES='1',
                      AERO_REUSE_IPC='1',AERO_VERIFY_MIGRATION_BYTES='0',AERO_IPC_CACHE_ROUND='1',
                      AERO_FORWARD_EVENT='0',AERO_PREBUILD_IPC='0',AERO_PROFILE_MIGRATION='1',
                      AERO_FIRST_WAVE_TRACE='0',AERO_WINDOW_PHASE_TRACE='0',AERO_LATE_ROUTE_PREPARE_ROWS='8')
    manifest=dict(created=run.utc(),code_sha=subprocess.check_output(['git','log','-1','--format=%H','--','B300/qwen_local084_followup_controls.py'],text=True).strip(),
                  end=end,runtime_code_sha=previous['code_sha'],config=previous['config'],strict_source_sha256=strict['source_sha256'])
    run.write(root/'manifest.json',manifest)
    original=run.command
    def command(job,model,port):
        kind,argv,env=original(job,model,port)
        argv.extend(('--max-total-tokens','990336'))
        if a.mode in ('adaptive32','adaptive64'):
            env['AERO_REGULAR_WINDOW']=a.mode.removeprefix('adaptive')
            env['AERO_RECOVERY_WINDOW']='8'
            env['AERO_EXPERIMENT_VARIANT']=''
        return kind,argv,env
    run.command=command
    run.event(root,'starting',trial=job.key)
    try:
        run.run_one(a,root,job,manifest)
    except BaseException as exc:
        run.event(root,'failed',trial=job.key,error=type(exc).__name__)
        raise
    finally:
        run.command=original


def report(a):
    root=path(a.private,a.domain,a.mode,a.length)
    out=a.out;out.mkdir(parents=True,exist_ok=False)
    paths=list((root/'runs').glob('*/done.json'))
    if len(paths)!=1:
        status=run.read(root/'status.json') if (root/'status.json').exists() else {}
        (out/'provenance.md').write_text(f'No complete actual arm. State {status.get("action","preflight_failed")}; {status.get("error","unknown")}. Private evidence retained.\n')
        print(json.dumps(dict(actual_complete=False,status=status.get('action','preflight_failed'))));return
    item=export.read_run(paths[0]);row=item[0];local=paths[0].parent
    audit=engine.audit(local/'server.log','aero')
    if not audit['active'] or any(row[k]!=audit[k] for k in export.CHECKS):
        raise ValueError('Actual backend audit differs')
    lines=(local/'server.log').read_text(errors='replace').splitlines()
    ranks=[];expected=None
    for rank in range(8):
        logs=[line for line in lines if f' EP{rank}]' in line]
        kv=[int(m[1]) for line in logs if (m:=re.search(r'KV Cache is allocated\. #tokens: (\d+)',line))]
        issues=[(int(m[1]),int(m[2])) for line in logs if (m:=engine._ISSUE.search(line))]
        commits=[(int(m[1]),int(m[3])) for line in logs if (m:=engine._COMMIT.search(line))]
        fixed=sum(line.endswith(f'[B300] variant={a.mode}') for line in logs) if a.mode.startswith('fixed') else 0
        window=int(a.mode.removeprefix('fixed')) if a.mode.startswith('fixed') else (int(a.mode[8:]) if a.mode in ('adaptive32','adaptive64') else 16)
        if len(kv)!=1 or not any('qwen audit passed' in line for line in logs) or fixed!=int(a.mode.startswith('fixed')) or not any(f'TRACK: window={window} recovery=8 budget=300 min_swaps=8' in line for line in logs):
            raise ValueError('Actual rank policy, live weights or KV unverified')
        if commits!=[(n,sum(p[1] for p in issues[:i+1])) for i,(_,n) in enumerate(issues)] or (expected is not None and issues!=expected):
            raise ValueError('Rank actual commit sequence differs')
        expected=issues
        ranks.append(dict(rank=rank,kv_tokens=kv[0],mode=a.mode,commits=len(commits),pairs=sum(p[1] for p in issues)))
    if len(set(r['kv_tokens'] for r in ranks))!=1 or len(expected)!=row['commits'] or sum(p[1] for p in expected)!=row['committed_pairs']:
        raise ValueError('Actual allrank counts differ')
    times=sorted(json.loads(line)['ttft_ms'] for line in (local/'requests.jsonl').open())
    stats=dict(row,kv_tokens=ranks[0]['kv_tokens'],p90_ttft_ms=times[math.ceil(.9*len(times))-1],actual_migration=bool(row['commits']))
    ref=(a.private/f'q235-local083-{a.domain}-fixed16-01' if a.domain!='prover_book' else path(a.private,a.domain,'fixed16',a.length))
    refpaths=list((ref/'runs').glob('*/done.json'))
    if refpaths:
        other=export.read_run(refpaths[0])
        manifest=run.read(root/'manifest.json')
        reference_manifest=run.read(ref/'manifest.json')
        for key in ('runtime_code_sha','strict_source_sha256','config'):
            if manifest[key]!=reference_manifest[key]:
                raise ValueError('Reference runtime differs')
        # Driver revisions differ, but the runtime, workload and measurement
        # configuration above must be identical. Retain both actual revisions.
        pair=export.compare((dict(row,code_sha=other[0]['code_sha']),item[1],item[2]),other)
        pair['code_sha']=row['code_sha']
        pair['reference_code_sha']=other[0]['code_sha']
        stats['matching_fixed16']=pair['matching_requests']
        refkv={int(m[1]) for line in (refpaths[0].parent/'server.log').open(errors='replace') if (m:=re.search(r'KV Cache is allocated\. #tokens: (\d+)',line))}
        stats['matched_fixed16_pool']=refkv=={ranks[0]['kv_tokens']}
        save(out/'pairs.csv',[pair])
    save(out/'summary.csv',[stats]);save(out/'rank-evidence.csv',ranks)
    save(out/'windows.csv',[dict(zip(export.WINDOW_FIELDS,r)) for r in export.window_rows(local,row)])
    if a.domain=='prover_book' and a.mode in ('fixed32','fixed64','adaptive32','adaptive64'):
        control='fixed32' if a.mode=='adaptive32' else 'fixed64'
        phases=[]
        agreement=[]
        reference_rows=None
        modes=('fixed16','aero',control,a.mode) if a.mode in ('adaptive32','adaptive64') else ('fixed16','aero',a.mode)
        all_records={}
        for mode in modes:
            trial=next((path(a.private,a.domain,mode,a.length)/'runs').glob('*/done.json')).parent
            records=[json.loads(line) for line in (trial/'requests.jsonl').open()]
            if len(records)!=8192 or any((r['index'],r['phase'],r['domain'],r['input_tokens'],r['output_tokens'],r['first_chunk_tokens'])!=(i,i//4096,'prover' if i<4096 else 'book',1024,32,1) for i,r in enumerate(records)):
                raise ValueError('Invalid drained dual stream')
            if reference_rows is None:reference_rows=records
            if any(any(left[k]!=right[k] for k in ('index','phase','domain','input_sha256','input_tokens','output_tokens')) for left,right in zip(reference_rows,records)):
                raise ValueError('Frozen dual inputs differ')
            if min(r['start_s'] for r in records[4096:])<max(r['end_s'] for r in records[:4096]):
                raise ValueError('Prover did not drain before Book')
            all_records[mode]=records
            for domain,lo,hi in (('prover',0,4096),('book',4096,8192)):
                segment=records[lo:hi]; duration=max(r['end_s'] for r in segment)-min(r['start_s'] for r in segment)
                phases.append(dict(mode=mode,domain=domain,requests=len(segment),seconds=duration,requests_per_s=len(segment)/duration,mean_ttft_ms=sum(r['ttft_ms'] for r in segment)/len(segment),mean_tpot_ms=sum(r['tpot_ms'] for r in segment)/len(segment)))
                agreement.append(dict(mode=mode,domain=domain,requests=len(segment),matching_fixed16=sum(x['output_sha256']==y['output_sha256'] for x,y in zip(reference_rows[lo:hi],segment))))
        save(out/'dual-phases.csv',phases);save(out/'dual-output-agreement.csv',agreement)
        if a.mode in ('adaptive32','adaptive64'):
            from itertools import groupby
            from qwen_local087_window_audit import window_summary, read_arm, kv_tokens
            windows_summary=[]
            comparisons=[]
            for mode in ('aero',control,a.mode):
                arm_path,record,windows=read_arm(a.private,path(a.private,a.domain,mode,a.length).name)
                if kv_tokens(arm_path)!=990336:
                    raise ValueError('Adaptive comparison KV differs')
                summary,_=window_summary(a.domain,mode,record[0],windows)
                summary['longest_nonempty']=max((sum(1 for _ in group) for nonempty,group in
                    groupby(w['samples']>0 for w in windows) if nonempty),default=0)
                windows_summary.append(summary)
                if mode!=a.mode:
                    pair=export.compare((dict(row,code_sha=record[0]['code_sha']),item[1],item[2]),record)
                    pair.update(code_sha=row['code_sha'],reference_code_sha=record[0]['code_sha'],reference_mode=mode)
                    comparisons.append(pair)
            save(out/'window-diagnostics.csv',windows_summary)
            save(out/'adaptive-comparisons.csv',comparisons)
            save(out/'adaptive-output-agreement.csv',[
                dict(baseline=mode,domain=domain,requests=hi-lo,matching=sum(
                    x['output_sha256']==y['output_sha256'] for x,y in zip(all_records[a.mode][lo:hi],all_records[mode][lo:hi])))
                for mode in ('aero',control) for domain,lo,hi in (('prover',0,4096),('book',4096,8192))])
    (out/'provenance.md').write_text('Actual EP8 C128 1024/32 same strict runtime and explicit KV cap. Single-domain Fixed16 references are already measured LOCAL-083 arms; the dual workload uses exactly the two frozen single-domain streams with drained boundary and one service/clock. Actual all-rank mode, route, weight audit and commit sequence verified. Full outputs compared and differences retained.\n')
    if a.mode in ('adaptive32','adaptive64'):
        with (out/'provenance.md').open('a') as f:
            f.write(f'LOCAL-{94 if a.mode=="adaptive32" else 93:03d} single-arm sensitivity diagnostic: adaptive regular window {a.mode[8:]}, recovery window 8, original adaptive thresholds and 300-step budget. Reuses retained Adaptive16/8 and Fixed{a.mode[8:]} controls. The fixed-policy variant is disabled. Do not replace the default AERO result with this diagnostic.\n')
    print(json.dumps({k:stats.get(k) for k in ('requests','requests_per_s','output_tokens_per_s','sampled_forwards','commits','committed_pairs','kv_tokens','matching_fixed16','matched_fixed16_pool')}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run','report'));p.add_argument('--private',type=Path,required=True)
    p.add_argument('--domain',choices=('prover','book','prover_book'));p.add_argument('--mode',choices=('fixed16','fixed32','fixed64','aero','adaptive32','adaptive64'))
    p.add_argument('--length',type=int,default=32);p.add_argument('--until',default='2026-12-24T03:08:21Z')
    p.add_argument('--port',type=int,default=31080);p.add_argument('--out',type=Path)
    p.add_argument('--min-start-seconds',type=int,default=8100)
    p.add_argument('--archive-reserve-seconds',type=int,default=2700)
    a=p.parse_args();os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if a.archive_reserve_seconds<900 or a.min_start_seconds<=a.archive_reserve_seconds:
        p.error('Require at least 15 minutes of archive reserve and positive run budget')
    if a.action=='prepare':prepare(a.private)
    elif a.action=='run':execute(a)
    else:report(a)

if __name__=='__main__':main()
