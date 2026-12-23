"""Drive real V3 pinned cohort demand, then verify cached dummy on serial probes."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

import client
import engine
import run
from model_fixed_cohort import fixed_requests,server_args,traces
from model_formal_arm_report import evidence,write_csv
from model_sparse_handle_service import activation
from model_sparse_probe_diagnostic import use_cached_dummy
from patch_native_rank_reduce import skip_unused_virtual_groups
from model_commit_progress import commit_bounds


def paths(root):
    private=(root/'private').resolve()
    return private,private/'v3-cached-drive-01',private/'v3-fixed-cohort-03'


def launch(root,end):
    if end-time.time()<8100:
        raise RuntimeError('Startup reserve reached')
    private,folder,original=paths(root)
    folder.mkdir()
    runtime=folder/'runtime'
    shutil.copytree(private/'v3-fixed-cohort-08/fixed-runtime',runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    skip_unused_virtual_groups(runtime/'sglang')
    use_cached_dummy(runtime/'sglang')
    dispatcher=runtime/'sglang/srt/layers/moe/token_dispatcher/deepep.py'
    code=dispatcher.read_text()
    anchor='                            return result, event\n'
    if code.count(anchor)!=1:
        raise ValueError('Unexpected sparse success return anchor')
    code=code.replace(anchor,'''                            if __import__('os').path.isfile(__import__('os').environ.get('B300_SHORT_SERIAL', '')):
                                logger.info("[AERO-LOCAL070-SERIAL] layer=%d source_rows=%d", self._virtual_layer_id, self._native_logical_ids.shape[0])
'''+anchor)
    compile(code,str(dispatcher),'exec');dispatcher.write_text(code)
    model,cmd,flags=server_args(root,'v3','aero',31400,True,runtime,'native-rank')
    flags.update(B300_COHORT_TRACE=str(folder),AERO_SPARSE_NATIVE_HANDLE='optimized',AERO_VERIFY_NATIVE_RANK='0',
                 B300_SHORT_SERIAL=str(folder/'serial-active'))
    config=run.read(original/'cohorts.json')
    config.update(cohorts=config['cohorts'][:12],traced=[])
    run.write(folder/'cohorts.json',config)
    run.write(folder/'launch.json',dict(argv=cmd,flags=flags))
    stream=private/'v3-dual-input-01/prover_book-2048-1024-1.jsonl'
    book=private/'v3-fixed-formal-input-01/book-4096-1024-1.jsonl'
    jobs,_=client.prepare(book)
    probes=[jobs[i*len(jobs)//4] for i in range(4)]
    serial_jobs=[(dict(meta,source_index=meta['index'],index=i),body) for i,(meta,body) in enumerate(probes*6)]
    run.event(folder,'starting',trial='cached-drive')
    url='http://127.0.0.1:31400'
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,model,folder/'server.log',min(end-2700,time.time()+480))
            run.event(folder,'measuring',trial='actual-fixed-warmup')
            fixed_requests(url,stream,config,folder,'v3',True,'09')
            (folder/'serial-active').touch()
            run.event(folder,'measuring',trial='serial-after-warmup')
            rows,timing=asyncio.run(client.measure(url+'/generate',serial_jobs,1,1,30))
            run.write(folder/'serial.json',rows)
            run.write(folder/'serial-timing.json',timing)
        finally:
            run.stop(proc)
            run.write(folder/'audit.json',engine.audit(folder/'server.log','aero'))
    run.event(folder,'done',trial='cached-drive')


def assess(root,out):
    _,folder,original=paths(root)
    config=run.read(folder/'cohorts.json')
    actual=run.read(folder/'outputs.json') if (folder/'outputs.json').is_file() else []
    expected=[r for r in run.read(original/'identity/outputs.json') if r['cohort'] in config['cohorts']]
    matched=traces(folder)[3]
    reference=traces(original/'identity')[3]
    match_count=sum(('batch-'+str(c)) in matched and any(reference.get(tag+str(c))==matched['batch-'+str(c)]
                    for tag in ('batch-','trace-')) and all(all(v is not None for v in step) for step in matched['batch-'+str(c)]) for c in config['cohorts'])
    exact=sum((a['index'],a['input_sha256'],a['output_sha256'])==(b['index'],b['input_sha256'],b['output_sha256']) for a,b in zip(actual,expected))
    probes=run.read(folder/'serial.json') if (folder/'serial.json').is_file() else []
    refs={r['index']:r for r in (json.loads(line) for line in (original/'book-identity/probes_before.jsonl').open())}
    rows=[dict(index=r['index'],source_index=r['source_index'],completed='error' not in r,
               exact_to_native='error' not in r and r['input_sha256']==refs[r['source_index']]['input_sha256'] and
               r.get('output_sha256')==refs[r['source_index']]['output_sha256'],start_s=r['start_s'],end_s=r['end_s']) for r in probes]
    audit=engine.audit(folder/'server.log','aero')
    active,sparse=activation(folder,'optimized')
    ranks,rank_valid=evidence(folder,'aero')
    hits={r:[] for r in range(8)}
    checks={r:[0,0] for r in range(8)}
    for line in (folder/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        event=re.search(r'\[AERO-LOCAL070-SERIAL\] layer=(\d+) source_rows=(\d+)',line)
        if rank and event:
            hits[int(rank[1])].append((int(event[1]),int(event[2])))
        if rank:
            checks[int(rank[1])][0]+=int('IPC byte audit passed' in line)
            checks[int(rank[1])][1]+=int('published mapping audit passed' in line)
    for row in ranks:
        row['byte_audits'],row['map_audits']=checks[row['rank']]
    hit_rows=[dict(rank=r,actual_serial_sparse_calls=len(values),actual_serial_sparse_layers=len({v[0] for v in values}),
                   minimum_source_rows=min((v[1] for v in values),default=''),maximum_source_rows=max((v[1] for v in values),default=''),
                   single_row_calls=sum(v[1]==1 for v in values)) for r,values in hits.items()]
    serial_after_commit=False
    if (folder/'serial-timing.json').is_file():
        timing=run.read(folder/'serial-timing.json')
        bounds=commit_bounds(folder/'server.log',timing['start_unix_ns']/1e9)
        serial_after_commit=any(c[4] is not None and any(r['start_s']>c[4] and r['exact_to_native'] for r in rows) for c in bounds)
    passed=bool(len(actual)==len(expected)==96 and exact==96 and len(rows)==24 and all(r['exact_to_native'] for r in rows)
                and active and rank_valid and audit['sampled_forwards'] and audit['searches'] and audit['commits'] and not audit['staging_skips']
                and serial_after_commit and all(h['actual_serial_sparse_calls'] for h in hit_rows)
                and len(ranks)==8 and all(r['byte_audits']==r['map_audits']==r['committed'] for r in ranks))
    out.mkdir(parents=True,exist_ok=False)
    run.write(out/'gate.json',dict(passed=passed,actual_warmup_outputs=len(actual),exact_warmup_outputs=exact,
              actual_matched_global_cohorts=match_count,actual_serial_outputs=len(rows),exact_serial_outputs=sum(r['exact_to_native'] for r in rows),
              serial_after_real_commit=serial_after_commit,actual_sparse_all_ranks=active,actual_samples=audit['sampled_forwards'],
              actual_searches=audit['searches'],actual_commits=audit['commits'],actual_pairs=audit['committed_pairs'],staging_skips=audit['staging_skips']))
    write_csv(out/'serial.csv',rows)
    write_csv(out/'rank-evidence.csv',ranks)
    write_csv(out/'sparse-layers.csv',sparse)
    write_csv(out/'serial-sparse-hits.csv',hit_rows)
    (out/'provenance.md').write_text('Actual short V3 original 12 pinned cohorts from frozen dual fixed input '
        'drive normal AERO route collection and planning, then 24 serial Book probes in the same service. '
        'The cached source dummy is initialized before combine, and per-serial successful sparse-path markers '
        'establish actual execution on all ranks, including small source rows. The cached repair gate requires '
        'exact warmup and serial outputs, with actual global membership recorded, real committed migration '
        'and at least one exact serial sent after the commit interval. This is a correctness diagnostic.\n')
    return passed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('run','report'))
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--until')
    p.add_argument('--out',type=Path)
    a=p.parse_args();os.umask(0o077)
    if a.action=='run':
        def interrupted(*_):raise TimeoutError('Cached drive interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        launch(a.root,run.deadline(a.until))
    else:
        print('gate',assess(a.root,a.out))
