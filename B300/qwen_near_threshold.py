"""Select a short single-domain stream from actual window plans, then measure four arms."""
import argparse
import asyncio
from collections import Counter
import csv
import fcntl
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
import time

import numpy as np

if __package__:
    from . import run,client,engine,export,qwen_extended,workload
else:
    import run,client,engine,export,qwen_extended,workload

COUNT=1024
SETTINGS=((128,4),(128,8),(128,16),(256,4),(256,8),(256,16))
STOP=re.compile(r'\[B300-NEAR-STOP\] window=(\d+) tolerance=(\d+) reason=(\w+) residual_eligible=(\d+) steps=(\d+)')


def prepare(root,model):
    from transformers import AutoTokenizer
    base=root/'private/q235-near-input-01';base.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    for length in sorted({x[0] for x in SETTINGS}):
        job=run.Trial('prefill',8,COUNT,length,1,8,1,'prover','identity')
        stream=base/job.stream
        if not stream.exists():
            info=workload.build(tok,'prover',COUNT,length,1,stream)
            run.write(stream.with_suffix('.metadata.json'),info)
            stream.with_suffix('.sha256').write_text(run.sha(stream))
        if run.sha(stream)!=stream.with_suffix('.sha256').read_text():
            raise ValueError('Frozen short stream changed')
        client.prepare(stream)
    return base


def capture(root,model,base,end,port,folder):
    from sglang.srt.managers.pb_oeplb.paper_planner import build_swap_plan
    if folder.exists():raise FileExistsError('Preserve earlier near capture')
    folder.mkdir();windows=folder/'windows';windows.mkdir()
    trial=run.Trial('prefill',8,COUNT,128,1,8,1,'prover','aero')
    _,cmd,env=run.command(trial,model,port)
    env.update(AERO_NEAR_CAPTURE='1',AERO_STOP_TOLERANCE='1',B300_NEAR_WINDOWS=str(windows))
    run.write(folder/'launch.json',dict(argv=cmd,overrides=env))
    url=f'http://127.0.0.1:{port}';log=folder/'server.log';selected=[]
    run.event(folder,'starting')
    with log.open('wb') as fp:
        proc=subprocess.Popen(cmd,env={**os.environ,**env},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,model,log,min(end-2700,time.time()+420))
            for length,c in SETTINGS:
                job=run.Trial('prefill',8,COUNT,length,1,c,1,'prover','identity')
                jobs,meta=client.prepare(base/job.stream)
                prior=set(windows.glob('*.npz'))
                run.event(folder,'collecting',input_len=length,concurrency=c)
                rows,_=asyncio.run(client.measure(url+'/generate',jobs[:512],c,1,180))
                if len(rows)!=512 or any('error' in r or r['output_tokens']!=1 for r in rows):
                    raise ValueError('Incomplete short capture')
                new=sorted(set(windows.glob('*.npz'))-prior)
                for window in new[1:]:
                    with np.load(window,allow_pickle=False) as w:
                        work,mapping,blocks=w['padded'],w['mapping'],w['blocks']
                        if not np.all(mapping==np.arange(128)):
                            raise ValueError('Capture changed initial layout')
                        plans=[build_swap_plan(work,mapping,8,blocks,300,t) for t in (0,1,2)]
                        digests=[hashlib.sha256(repr(p.swaps).encode()).hexdigest() for p in plans]
                        layouts=[hashlib.sha256(p.placement.tobytes()).hexdigest() for p in plans]
                        for t,p in enumerate(plans):
                            selected.append(dict(length=length,concurrency=c,window=int(window.stem),samples=int(w['samples']),
                                route_items=int(w['raw'].sum()),threshold=t,steps=p.steps,pairs=len(p.swaps),reason=p.stop_reason,
                                plan_sha256=digests[t],layout_sha256=layouts[t],distinct_plans=len(set(digests)),distinct_layouts=len(set(layouts))))
                if proc.poll() is not None:raise ValueError('Capture server exited')
            audit=engine.audit(log,'aero')
            if not audit['active'] or audit['commits']:
                raise ValueError('Capture lacked routing or changed placement')
            run.write(folder/'audit.json',audit)
        finally:run.stop(proc)
    if not selected:raise ValueError('No complete captured windows')
    write(folder/'screen.csv',selected)
    scores={}
    for setting in SETTINGS:
        rs=[r for r in selected if (r['length'],r['concurrency'])==setting and r['threshold']==0]
        if rs:scores[setting]=(sum(r['distinct_layouts']==3 and r['distinct_plans']==3 for r in rs)/len(rs),
                               sum(r['distinct_layouts']>1 and r['distinct_plans']>1 for r in rs)/len(rs))
    choice=max(scores,key=scores.get)
    length,c=choice
    _,meta=client.prepare(base/f'prover-{COUNT}-{length}-1.jsonl')
    choice_record=dict(length=length,concurrency=c,requests=COUNT,workload_sha256=meta['workload_sha256'],
                       fully_separated_fraction=scores[choice][0],any_separated_fraction=scores[choice][1])
    run.write(folder/'choice.json',choice_record)
    run.event(folder,'checked',**choice_record)


def write(path,rows):
    with path.open('x',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def launch(args,root,model,base,end):
    capture_folder=root/'private/q235-near-capture-01'
    choice=run.read(capture_folder/'choice.json');length,c=choice['length'],choice['concurrency']
    method='identity' if args.arm=='identity' else 'aero'
    tolerance=1 if method=='identity' else int(args.arm)
    folder=root/'private'/f'q235-near-threshold-{args.arm}-01'
    args.model=model;args.model_id='q235';args.baselines='default'
    os.environ.update(AERO_NEAR_CAPTURE='0',AERO_STOP_TOLERANCE=str(tolerance))
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    job=run.Trial('prefill',8,COUNT,length,1,c,1,'prover',method)
    folder.mkdir(exist_ok=True);(folder/'inputs').mkdir(exist_ok=True)
    for ext in ('.jsonl','.sha256','.metadata.json'):
        src=(base/job.stream).with_suffix(ext);dst=(folder/'inputs'/job.stream).with_suffix(ext)
        if not dst.exists():shutil.copyfile(src,dst)
        if run.sha(src)!=run.sha(dst):raise ValueError('Changed input copy')
    run.write(folder/'threshold.json',dict(choice,tolerance=tolerance,method=method))
    manifest=run.session(args,folder)
    path=folder/'runs'/job.key
    if path.exists():raise FileExistsError('Preserve earlier threshold arm')
    if end-time.time()<8100:raise ValueError('Closeout reserve')
    run.event(folder,'starting',trial=job.key,tolerance=tolerance,length=length,concurrency=c)
    run.run_one(args,folder,job,manifest)
    record=export.read_run(path/'done.json');row=record[0]
    if row['workload_sha256']!=choice['workload_sha256']:raise ValueError('Measured stream differs from frozen choice')
    run.event(folder,'checked',trial=job.key,commits=row['commits'],requests=row['requests'])


def report(root,arm,out):
    private=root/'private'
    if arm=='capture':
        source=private/'q235-near-capture-01';out.mkdir(parents=True,exist_ok=False)
        for name in ('screen.csv','choice.json'):shutil.copyfile(source/name,out/name)
        (out/'provenance.md').write_text('Actual short single-domain route capture with initial Identity placement and no issued migrations. First window per setting discarded for possible boundary overlap. Selection uses only distinct ordered plan and final placement digests, budget 300; no timing selection or performance claim.\n')
        return
    folder=private/f'q235-near-threshold-{arm}-01';info=run.read(folder/'threshold.json')
    path=next((folder/'runs').glob('*/done.json')).parent
    row,outputs,probes=export.read_run(path/'done.json')
    refpath=next((private/'q235-near-threshold-identity-01/runs').glob('*/done.json'))
    other=export.read_run(refpath)
    pair=export.compare((row,outputs,probes),other)
    audit=engine.audit(path/'server.log',row['method'])
    if not audit['active'] or any(row[k]!=audit[k] for k in export.CHECKS):raise ValueError('Unconfirmed arm evidence')
    ranks=set();stops=[]
    with (path/'server.log').open(errors='replace') as log:
        for line in log:
            if f'[B300-NEAR-CONFIG] tolerance={info["tolerance"]} capture=0' in line and (m:=engine._RANK.search(line)):ranks.add(int(m[1]))
            if m:=STOP.search(line):stops.append(dict(zip(('window','tolerance','reason','residual_eligible','steps'),m.groups())))
    if arm!='identity' and ranks!=set(range(8)):raise ValueError('Missing all-rank tolerance activation')
    reasons=Counter(s['reason'] for s in stops)
    if (len(stops)!=row['searches'] or any(s['tolerance']!=str(info['tolerance']) for s in stops)
            or set(reasons)-{'budget','threshold','no_candidate'}):
        raise ValueError('Stopping records differ from actual search evidence')
    out.mkdir(parents=True,exist_ok=False)
    with (path/"requests.jsonl").open() as fp:
        latencies=sorted(json.loads(line)["ttft_ms"] for line in fp)
    percentiles={f'p{p}_ttft_ms':latencies[math.ceil(p*len(latencies)/100)-1] for p in (50,90,99)}
    write(out/'summary.csv',[dict(row,tolerance=info['tolerance'],matching_identity=pair['matching_requests'],
        budget_stops=reasons['budget'],threshold_stops=reasons['threshold'],no_candidate_stops=reasons['no_candidate'],**percentiles)])
    if stops:write(out/'stops.csv',stops)
    if arm!='identity':write(out/'pairs.csv',[dict(pair,tolerance=info['tolerance'])])
    windows=list(dict(zip(export.WINDOW_FIELDS,r)) for r in export.window_rows(path,row))
    if windows:write(out/'windows.csv',windows)
    (out/'provenance.md').write_text(f'Frozen short single Prover domain 1-output stream, threshold {info["tolerance"]}, code {row["code_sha"]}. Actual service configuration, route evidence and original Identity output agreement {pair["matching_requests"]}/{row["requests"]}. Actual commits {row["commits"]}, pairs {row["committed_pairs"]}, staging skips {row["staging_skips"]}. Nearest-rank TTFT percentiles. Search stops: budget {reasons["budget"]}, threshold {reasons["threshold"]}, no candidate {reasons["no_candidate"]}. The selection screen observed plan/layout separation in {info["any_separated_fraction"]:.1%} of the chosen setting windows. Interpret the timing within that measured condition. Ordered plans and stop classes retained in private logs and public aggregate tables.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True);p.add_argument('--preflight',type=Path,required=True)
    p.add_argument('--arm',choices=('capture','identity','0','1','2'),required=True);p.add_argument('--port',type=int,default=31080)
    p.add_argument('--report-out',type=Path);args=p.parse_args();os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    root=args.root.resolve();private=root/'private';old=run.read(private/'q235-prefill-01/manifest.json');model=Path(old['config']['model'])
    end=qwen_extended.check_extension(args,old,run.read(private/'q235-prover-book-01/manifest.json'))
    if args.report_out:report(root,args.arm,args.report_out)
    else:
        base=prepare(root,model)
        with (private/'.campaign.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.arm=='capture':capture(root,model,base,end,args.port,private/'q235-near-capture-01')
            else:launch(args,root,model,base,end)
