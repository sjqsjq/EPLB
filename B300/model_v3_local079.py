"""V3-only full stream baseline runner for LOCAL-079."""
import argparse, asyncio, hashlib, json, math, os, re, shutil, signal, subprocess, time
from pathlib import Path
import numpy as np
import client, engine, run
from model_formal_arm_report import evidence, write_csv

CAP=1767296

def paths(root,flow,arm):
    private=(root/'private').resolve()
    folder=private/f'v3-local079-{flow}-{arm}-01'
    return private,folder

def stream_path(private,flow):
    name={'prover':'prover-16384-1024-1','book':'book-16384-1024-1','dual':'prover_book-8192-1024-1','decode':'prover-4096-1024-128','c256':'prover-16384-1024-1'}[flow]
    return private/'v3-fixed-formal-input-01'/f'{name}.jsonl'

def check_profile(private,domain,stream):
    base=private/'v3-independent-calibration-01';profile=base/f'{domain}-profile.json';meta=run.read(profile.with_suffix('.metadata.json'))
    a={json.loads(s)['input_sha256'] for s in (base/f'{domain}-512-1024-1.jsonl').open()};b={json.loads(s)['input_sha256'] for s in stream.open()}
    if a&b or meta['profile_sha256']!=run.sha(profile):raise ValueError('Independent calibration overlaps test or profile differs')
    return profile,dict(calibration_unique=len(a),test_unique=len(b),overlap=0,profile_sha256=run.sha(profile),actual_native_forward_count=meta['actual_native_forward_count'])

def execute(root,flow,arm,end):
    private,folder=paths(root,flow,arm);folder.mkdir(exist_ok=False)
    stream=stream_path(private,flow);jobs,config=client.prepare(stream);concurrency=256 if flow=='c256' else 128
    prior=private/'v3-fixed-cohort-06';src=run.read(prior/('prover-aero' if arm=='aero' else 'prover-repeat')/'launch.json');cmd,flags=src['argv'],src['flags']
    cfg=folder/'runtime';shutil.copytree(prior/'runtime',cfg,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    flags.update(PYTHONPATH=str(cfg),AERO_VERIFY_MIGRATION_BYTES='0')
    if any(flags[k]!='0' for k in ('AERO_CANONICAL_MOE_SUM','AERO_NATIVE_RANK_REDUCE','AERO_VIRTUAL_RANK_SUM')):raise ValueError('Native combine required')
    proof={};redundancy=16 if arm in ('static','eplb') else 0
    cmd[cmd.index('--ep-num-redundant-experts')+1]=str(redundancy)
    cmd[cmd.index('--mem-fraction-static')+1]='0.84' if redundancy else '0.801'
    cmd.extend(('--max-total-tokens',str(CAP)))
    if arm in ('static','datafore','moetuner'):
        domain='book' if flow=='book' else 'prover';profile,proof=check_profile(private,domain,stream)
        if arm!='static':
            profile=private/f'v3-local079-{flow}-styles'/f'{arm}.json'
            if not profile.is_file():raise ValueError('Actual independently constructed map missing')
        cmd.extend(('--init-expert-location',str(profile)))
        loc=cfg/'sglang/srt/eplb/expert_location.py';code=loc.read_text();anchor='''        return ExpertLocationMetadata._init_raw(
            server_args=server_args,
            ep_size=common["ep_size"],
            physical_to_logical_map=physical_to_logical_map,
            logical_to_all_physical_map=logical_to_all_physical_map,
        )'''
        if code.count(anchor)!=1:raise ValueError('Static mapping audit anchor missing')
        code=code.replace(anchor,'''        result = ExpertLocationMetadata._init_raw(
            server_args=server_args,
            ep_size=common["ep_size"],
            physical_to_logical_map=physical_to_logical_map,
            logical_to_all_physical_map=logical_to_all_physical_map,
        )
        actual = result.physical_to_logical_map_cpu
        digest = __import__('hashlib').sha256(actual.to(torch.int32).contiguous().numpy().tobytes()).hexdigest()
        logger.info("[B300] static map verified rank=%d sha=%s", torch.distributed.get_rank(), digest)
        return result''');compile(code,str(loc),'exec');loc.write_text(code)
    elif arm=='eplb':cmd.extend(('--enable-eplb','--eplb-rebalance-num-iterations','100','--expert-distribution-recorder-buffer-size','32'))
    elif arm=='aero':
        loc=cfg/'sglang/srt/managers/pb_oeplb/controller.py';code=loc.read_text();anchor='        cfg.max_total_ops = 32\n';assert code.count(anchor)==1;code=code.replace(anchor,'');compile(code,str(loc),'exec');loc.write_text(code)
        cmd[cmd.index('--pb-oeplb-max-total-ops')+1]='300'
    config.update(concurrency=concurrency,probes=0)
    run.write(folder/'launch.json',dict(argv=cmd,flags=flags,workload_sha256=config['workload_sha256']))
    run.write(folder/'manifest.json',dict(flow=flow,arm=arm,workload=config,profile=proof,requested_pool=CAP,redundancy=redundancy))
    url='http://127.0.0.1:'+cmd[cmd.index('--port')+1];kind='static' if arm in ('static','datafore','moetuner') else arm
    run.event(folder,'starting',trial=arm)
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        run.write(folder/'pid.json',dict(pid=proc.pid,started_ns=time.time_ns()))
        try:
            run.ready(proc,url,(root/'models/v3').resolve(),folder/'server.log',min(end-2700,time.time()+480))
            pool={int(x) for x in re.findall(r'KV Cache is allocated\..*?#tokens:\s*(\d+)',(folder/'server.log').read_text(errors='replace'))};run.write(folder/'actual-pool.json',dict(tokens=sorted(pool)))
            run.event(folder,'measuring',trial=arm)
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs,concurrency,config['output_len'],120,scenario=config['scenario']))
            with (folder/'requests.jsonl').open('wb') as fp:
                for row in rows:fp.write(client.encode(row)+b'\n')
            run.write(folder/'summary.json',client.summarize(config,rows,timing))
        finally:
            run.stop(proc);run.write(folder/'audit.json',engine.audit(folder/'server.log',kind))
    run.event(folder,'done',trial=arm)

def report(root,flow,arm,out):
    private,folder=paths(root,flow,arm);out.mkdir(exist_ok=False,parents=True)
    summary=run.read(folder/'summary.json') if (folder/'summary.json').exists() else {};audit=run.read(folder/'audit.json') if (folder/'audit.json').exists() else {};manifest=run.read(folder/'manifest.json') if (folder/'manifest.json').exists() else {}
    kind='static' if arm in ('static','datafore','moetuner') else arm
    ranks,rank_ok=evidence(folder,kind);rows=[json.loads(x) for x in (folder/'requests.jsonl').open()] if (folder/'requests.jsonl').exists() else []
    ok=bool(summary.get('valid') and summary.get('completed')==manifest.get('workload',{}).get('count') and not summary.get('errors'))
    actual=[r['kv_tokens'] for r in ranks];same=len(actual)==8 and all(x==CAP for x in actual)
    ref=private/'v3-native-one-shot-300-01-16384/identity' if flow=='prover' else paths(root,flow,'identity')[1]
    refsum=run.read(ref/'summary.json') if (ref/'summary.json').exists() else {};exact=None
    if ok and refsum.get('workload_sha256')==summary.get('workload_sha256'):
        refs=[json.loads(x) for x in (ref/'requests.jsonl').open()];exact=round(len(rows)*client.agreement(rows,refs))
    ttft=sorted(r['ttft_ms'] for r in rows if 'error' not in r and r.get('ttft_ms') is not None)
    real=bool(audit.get('active') and rank_ok and (arm!='eplb' or audit.get('eplb_updates',0)>=8) and (arm!='aero' or audit.get('commits',0)>0))
    result=dict(flow=flow,arm=arm,actual_complete=ok,actual_backend_verified=real,actual_same_target_pool=same,actual_pool_values=actual,completed=summary.get('completed'),requests_per_s=summary.get('requests_per_s'),duration_s=summary.get('duration_s'),mean_ttft_ms=summary.get('mean_ttft_ms'),p90_ttft_ms=ttft[math.ceil(.9*len(ttft))-1] if ttft else None,output_matches_native=exact,reference_req_s=refsum.get('requests_per_s'),reference_workload_same=refsum.get('workload_sha256')==summary.get('workload_sha256'),sampled_forwards=audit.get('sampled_forwards'),searches=audit.get('searches'),commits=audit.get('commits'),committed_pairs=audit.get('committed_pairs'),migration_host_ms=audit.get('host_ms'),eplb_updates=audit.get('eplb_updates'))
    run.write(out/'summary.json',result);run.write(out/'manifest.json',manifest);write_csv(out/'rank-evidence.csv',ranks)
    (out/'provenance.md').write_text('LOCAL-079 actual native-combine V3 service arm. Full client clock and actual pool are reported. Pool mismatch and incomplete or unverified work are retained as diagnostics. No output equality gate for continuation.\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','report'));p.add_argument('--root',type=Path,required=True);p.add_argument('--flow',required=True);p.add_argument('--arm',required=True);p.add_argument('--until');p.add_argument('--out',type=Path);a=p.parse_args();os.umask(0o077)
    def stop(*_):raise TimeoutError('Interrupted arm')
    signal.signal(signal.SIGTERM,stop)
    if a.action=='run':execute(a.root,a.flow,a.arm,run.deadline(a.until))
    else:print(json.dumps(report(a.root,a.flow,a.arm,a.out),indent=2))
