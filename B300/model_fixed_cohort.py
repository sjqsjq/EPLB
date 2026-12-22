"""Native DeepEP fixed-cohort diagnostics; preserve all observed arms and gate timing."""
import argparse
from collections import defaultdict
import csv
import fcntl
import json
import os
import math
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import Request

import client
import dual_output_agreement_audit as agreement
import engine
import modern
import modern_pilot
from v3_dual_canonical import probes
import run
from workload import digest

MODELS = ('v3', 'glm53', 'v41flash')
ARMS = ('identity', 'repeat', 'blocked', 'aero')


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)


def align(private, mid, out):
    reduction = 'native-rank' if mid == 'v3' else 'virtual'
    native = agreement.read(agreement.arm_path(private/f'{mid}-dual-canonical-native-01', mid, 'identity'))
    arms = [agreement.read(agreement.arm_path(private/f'{mid}-dual-{reduction}-audit-01', mid, arm))
            for arm in ('identity', 'repeat', 'aero')]
    if any(any(row[i][0] != native[i][0] for i in native) for row in arms):
        raise ValueError('Previous frozen inputs differ')
    pairs = [('native_identity', native, arms[0]), ('native_repeat', native, arms[1]),
             ('native_aero', native, arms[2]), ('identity_repeat', arms[0], arms[1]),
             ('identity_aero', arms[0], arms[2]), ('repeat_aero', arms[1], arms[2])]
    mismatches = set(); detail = []
    for label, a, b in pairs:
        indices = agreement.disagreement(a, b, native)
        mismatches |= indices
        for i in sorted(indices):
            detail.append(dict(model=mid, comparison=label, domain='prover' if i < 1024 else 'book',
                               index=i, cohort=i//8, prior_exact_batch_available=False))
    # Include every divergent submitted index, its two adjacent eight-request cohorts,
    # and enough contiguous cohorts for planner windows even in a matching domain.
    selected = set()
    for i in mismatches:
        base = i//8
        selected.update(j for j in (base-1, base, base+1) if 0 <= j < 256 and j//128 == base//128)
    for first in (0, 128):
        selected.update(range(first, first+40))
    traces = {i//8 for i in mismatches}
    # Instrument two divergent cohorts per domain; remaining cohorts carry membership hashes.
    traced = set()
    for first in (0, 128):
        traced.update(sorted(j for j in traces if first <= j < first+128)[:2] or [first])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'prior_disagreement.csv', detail)
    config = dict(cohorts=sorted(selected), traced=sorted(traced), previous_mismatch_indices=len(mismatches),
                  previous_exact_membership=False)
    run.write(out/'cohorts.json', config)
    return config


def patch_runtime(root, private, mid):
    legacy = mid == 'v3'
    source = private/'v3-native-gather-runtime/python' if legacy else root/'runtime/modern-aero'
    target = private/f'{mid}-fixed-cohort-runtime-01'
    if (target/'cohort-ready').exists():
        return target
    if target.exists():
        raise FileExistsError('Preserve incomplete overlay')
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    package = target/'sglang/srt'
    shutil.copyfile(run.HERE/'model_fixed_cohort_hooks.py', package/'managers/pb_oeplb/cohort_trace.py')
    runner = package/'model_executor/model_runner.py'
    code = runner.read_text(); anchor = '        self.forward_pass_id += 1\n'
    if code.count(anchor) != 1:
        raise ValueError('Unexpected forward anchor')
    code = code.replace(anchor, anchor+'        from sglang.srt.managers.pb_oeplb import cohort_trace\n'
                        '        cohort_trace.begin(self, forward_batch)\n')
    # The module is loaded only in the traced overlay; formal timing uses the original runtime.
    runner.write_text(code); compile(code, str(runner), 'exec')
    topk = package/'layers/moe/topk.py'; code = topk.read_text()
    if legacy:
        anchor = '\n    return StandardTopKOutput(topk_weights, topk_ids, router_logits)'
        hook = ('    from sglang.srt.managers.pb_oeplb import cohort_trace\n'
                '    cohort_trace.route(getattr(expert_location_dispatch_info, "layer_id", None), topk_ids, topk_weights, True)\n')
    else:
        anchor = '    capture_routed_experts_if_allowed(topk_config, layer_id, routed_topk_ids)'
        hook = ('    from sglang.srt.managers.pb_oeplb import cohort_trace\n'
                '    cohort_trace.route(layer_id, routed_topk_ids, topk_weights)\n')
        control = package/'managers/pb_oeplb/modern.py'; src = control.read_text()
        old = '    ctrl = PBOEPLBController(cfg, proxy)'
        if src.count(old) != 1:
            raise ValueError('Unexpected modern control anchor')
        src = src.replace(old, '    if os.getenv("B300_COHORT_BLOCK") == "1":\n        cfg.min_swap_ops = cfg.max_total_ops + 1\n'+old)
        compile(src, str(control), 'exec'); control.write_text(src)
    if code.count(anchor) != 1:
        raise ValueError('Unexpected routing anchor')
    code = code.replace(anchor, hook+anchor); compile(code, str(topk), 'exec'); topk.write_text(code)
    (target/'cohort-ready').touch()
    return target


def server_args(root, mid, arm, port, trace, runtime):
    model = (root/'models'/mid).resolve()
    active = arm in ('blocked', 'aero')
    if mid == 'v3':
        os.environ['B300_STAGING_MIB'] = '6144'
        cmd, flags = engine.build(str(model), 'aero' if active else 'eplb' if arm == 'eplb' else 'identity', 8, port, mid)
        if arm == 'blocked':
            cmd[cmd.index('--pb-oeplb-min-swap-ops')+1] = '301'
        flags['AERO_VERIFY_MIGRATION_BYTES'] = str(int(arm == 'aero' and trace))
    else:
        cmd = modern_pilot.command(mid, model, port)
        flags = modern_pilot.flags('diagnostic' if arm == 'aero' and trace else 'aero' if active else 'identity', mid)
        flags['B300_COHORT_BLOCK'] = str(int(arm == 'blocked'))
    flags.update(PYTHONPATH=str(runtime), AERO_CANONICAL_MOE_SUM='0', AERO_VIRTUAL_RANK_SUM='0',
                 AERO_NATIVE_RANK_REDUCE='0', AERO_VERIFY_NATIVE_RANK='0')
    return model, cmd, flags


def fixed_requests(url, stream, config, dest):
    jobs, _ = client.prepare(stream)
    opener = run.build_opener(run.ProxyHandler({}))
    results = []
    for cohort in config['cohorts']:
        indices = range(cohort*8, cohort*8+8)
        payload = [json.loads(jobs[i][1])['input_ids'] for i in indices]
        marker = ('trace-' if cohort in config['traced'] else 'batch-') + str(cohort)
        (dest/'cohort').write_text(marker)
        body = dict(input_ids=payload, sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True), stream=False)
        req = Request(url+'/generate', json.dumps(body).encode(), {'Content-Type':'application/json'})
        begin = time.time()
        with opener.open(req, timeout=120) as response:
            outputs = json.load(response)
        if not isinstance(outputs, list) or len(outputs) != len(payload):
            raise ValueError('Unexpected batch response')
        for index, output in zip(indices, outputs):
            ids = output['output_ids']; meta = output['meta_info']
            if not client.token_ids(ids) or len(ids) != 1 or meta['prompt_tokens'] != 1024:
                raise ValueError('Incomplete cohort output')
            results.append(dict(index=index, cohort=cohort, input_sha256=jobs[index][0]['input_sha256'],
                                output_sha256=digest(ids), duration_s=time.time()-begin))
        run.write(dest/'outputs.json', results)
    (dest/'cohort').unlink(missing_ok=True)
    return results


def one_arm(args, folder, runtime, arm, config, stream, end):
    dest = folder/arm
    if dest.exists():
        raise FileExistsError('Preserve previous arm')
    dest.mkdir()
    model, cmd, flags = server_args(args.root, args.model, arm, args.port, True, runtime)
    flags['B300_COHORT_TRACE'] = str(dest)
    run.write(dest/'launch.json', dict(argv=cmd, flags=flags))
    run.event(folder, 'starting', trial=arm)
    url = f'http://127.0.0.1:{args.port}'
    with (dest/'server.log').open('wb') as log:
        proc = subprocess.Popen(cmd, env=dict(os.environ, **flags), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            limit = min(end-2700, time.time()+600)
            if args.model == 'v3':
                run.ready(proc, url, model, dest/'server.log', limit)
            else:
                modern.ready(proc, url, model, limit, dest/'server.log')
            run.event(folder, 'measuring', trial=arm)
            fixed_requests(url, stream, config, dest)
        finally:
            run.stop(proc)
            run.write(dest/'audit.json', engine.audit(dest/'server.log', 'aero' if arm in ('blocked','aero') else 'identity'))
    run.write(dest/'done.json', dict(completed=True))
    run.event(folder, 'done', trial=arm)


def traces(path):
    batches = defaultdict(list); routes = {}; layers = {}
    for rank in range(8):
        file = path/f'rank-{rank}.jsonl'
        if not file.exists():
            continue
        for row in map(json.loads, file.open()):
            key = (rank, row['cohort'])
            if row['kind'] == 'batch':
                batches[key].append((row['mode'], row['tokens'], row['input_sha256'], tuple(row['lengths'])))
            elif row['kind'] == 'route':
                routes[key+(row['forward'],row['layer'])] = (row['route_sha256'],row['weight_sha256'],row['physical_sha256'])
            else:
                layers[key+(row['forward'],row['layer'])] = row['sha256']
    return batches, routes, layers


def report(folder, out, only_arm=None):
    out.mkdir(parents=True, exist_ok=True)
    base = folder/'identity'; rows = []; trace_rows = []
    for arm in ARMS:
        if only_arm is not None and arm != only_arm:
            continue
        path = folder/arm
        if not path.exists():
            continue
        data = run.read(path/'outputs.json') if (path/'outputs.json').exists() else []
        ref = run.read(base/'outputs.json') if (base/'outputs.json').exists() else []
        audit = run.read(path/'audit.json') if (path/'audit.json').exists() else {}
        complete = (path/'done.json').exists()
        counts = sum(a['index']==b['index'] and a['input_sha256']==b['input_sha256'] and a['output_sha256']==b['output_sha256'] for a,b in zip(data,ref))
        bt,rt,lt = traces(path); bb,rb,lb = traces(base)
        keys = set(bt)|set(bb); common=set(bt)&set(bb)
        same = sum(bt[k]==bb[k] for k in common)
        # Compare trace only if actual forward membership is identical; use within-cohort order rather than global forward id.
        for k in sorted(common):
            if bt[k] != bb[k] or not k[1].startswith('trace-'):
                continue
            def normalize(table):
                items=sorted((key[2:],value) for key,value in table.items() if key[:2]==k)
                ids={v:i for i,v in enumerate(sorted({key[0] for key,_ in items}))}
                return {(ids[key[0]],key[1]):v for key,v in items}
            a,b=normalize(lt),normalize(lb); ar,br=normalize(rt),normalize(rb)
            diff=sorted(x for x in a.keys()&b.keys() if a[x]!=b[x]); rd=sorted(x for x in ar.keys()&br.keys() if ar[x][:2]!=br[x][:2])
            trace_rows.append(dict(arm=arm,rank=k[0],cohort=k[1],compared_layers=len(a.keys()&b.keys()),
                                   first_activation_difference=str(diff[0]) if diff else '', compared_routes=len(ar.keys()&br.keys()),
                                   first_logical_route_or_weight_difference=str(rd[0]) if rd else ''))
        rows.append(dict(arm=arm, complete=complete, outputs=len(data), matching_identity=counts,
                         identical_rank_cohort_membership=same, observed_rank_cohort_membership=len(keys),
                         commits=audit.get('commits'), committed_pairs=audit.get('committed_pairs'),
                         sampled_forwards=audit.get('sampled_forwards'), searches=audit.get('searches'),
                         issued_pairs=audit.get('issued_pairs'), staging_skips=audit.get('staging_skips')))
    write_csv(out/'summary.csv', rows); write_csv(out/'trace_comparison.csv',trace_rows)
    if (folder/'cohorts.json').exists():
        shutil.copyfile(folder/'cohorts.json',out/'cohorts.json')
    if (folder/'prior_disagreement.csv').exists():
        shutil.copyfile(folder/'prior_disagreement.csv',out/'prior_disagreement.csv')
    (out/'provenance.md').write_text('Native DeepEP fixed eight-request HTTP cohorts with a drain between cohorts, selected from actual prior mismatches and adjacent input indices. Prior exact scheduler membership is unavailable. Forward membership is observed via per-rank input tensor digests and sequence lengths; matching HTTP cohorts alone cannot establish identical scheduling. Trace compares activation and logical routing hashes only for equal observed rank/cohort membership; unmatched and missing traces remain gaps. All raw hashes and tensors stay private. Byte audit is enabled for the migrating diagnostic arm; modern diagnostic performs one swap and inverse when a real moved expert is hit. Diagnostic instrumentation and server startup are excluded from any formal timing claim.\n')
    return rows


def diagnostic_gate(folder, rows, config):
    if len(rows) != len(ARMS):
        return False
    expected = len(config['cohorts'])*8
    if any(not r['complete'] or r['outputs'] != expected or r['matching_identity'] != expected
           or r['identical_rank_cohort_membership'] != r['observed_rank_cohort_membership']
           or r['observed_rank_cohort_membership'] != len(config['cohorts'])*8 for r in rows):
        return False
    if any(r['commits'] for r in rows[:-1]) or not rows[-1]['commits']:
        return False
    # Every rank must have matching real issue/commit sequences and matching byte/map audits.
    log = (folder/'aero/server.log').read_text(errors='replace')
    for rank in range(8):
        lines = [line for line in log.splitlines() if (m:=engine._RANK.search(line)) and int(m[1])==rank]
        issued = [int(m[2]) for line in lines if (m:=engine._ISSUE.search(line))]
        committed = [int(m[1]) for line in lines if (m:=engine._COMMIT.search(line))]
        if (not issued or issued != committed or sum('IPC byte audit passed' in line for line in lines)!=len(committed)
                or sum('published mapping audit passed' in line for line in lines)!=len(committed)):
            return False
    return True


def prepare_formal(root, private, mid):
    folder = private/f'{mid}-fixed-formal-input-01';folder.mkdir(exist_ok=True)
    for domain in ('prover','book'):
        path=folder/f'{domain}-4096-1024-1.jsonl'; checksum=path.with_suffix('.sha256')
        if not path.exists():
            with path.with_suffix('.metadata.json').open('w') as log:
                subprocess.run([sys.executable,str(run.HERE/'workload.py'),'--model',str((root/'models'/mid).resolve()),
                                '--scenario',domain,'--count','4096','--input-len','1024','--output-len','1','--out',str(path)],
                               stdout=log,check=True,timeout=600)
            checksum.write_text(run.sha(path))
        if not checksum.exists() or checksum.read_text().strip()!=run.sha(path):
            raise ValueError('Frozen official input checksum mismatch')
        client.prepare(path)
    return folder


def formal_arm(args, folder, domain, arm, stream, end):
    dest=folder/f'{domain}-{arm}';dest.mkdir()
    private=(args.root/'private').resolve()
    runtime=private/'v3-native-gather-runtime/python' if args.model=='v3' else args.root/'runtime/modern-aero'
    model,cmd,flags=server_args(args.root,args.model,arm,args.port,False,runtime)
    if args.model!='v3' and arm=='eplb':
        cmd += ['--enable-eplb','--ep-num-redundant-experts','16','--eplb-rebalance-num-iterations','100',
                '--expert-distribution-recorder-buffer-size','32']
    run.write(dest/'launch.json',dict(argv=cmd,flags=flags,workload_sha256=client.prepare(stream)[1]['workload_sha256']))
    run.event(folder,'starting',trial=f'{domain}-{arm}')
    url=f'http://127.0.0.1:{args.port}'
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            limit=min(end-2700,time.time()+600)
            if args.model=='v3':run.ready(proc,url,model,dest/'server.log',limit)
            else:modern.ready(proc,url,model,limit,dest/'server.log')
            run.event(folder,'measuring',trial=f'{domain}-{arm}')
            cmd=[sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                 '--concurrency','128','--probes','4','--out',str(dest)]
            if arm!='identity':cmd+=['--reference',str(folder/f'{domain}-identity')]
            with (dest/'client.log').open('w') as fp:
                subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(1200,end-2700-time.time()))
        finally:
            run.stop(proc)
            run.write(dest/'audit.json',engine.audit(dest/'server.log',arm))
    run.write(dest/'done.json',dict(completed=True))
    run.event(folder,'done',trial=f'{domain}-{arm}')


def formal_report(folder):
    rows=[]
    for domain in ('prover','book'):
        for arm in ('identity','aero','eplb'):
            path=folder/f'{domain}-{arm}'
            if not path.exists():continue
            summary=run.read(path/'summary.json') if (path/'summary.json').exists() else {}
            audit=run.read(path/'audit.json') if (path/'audit.json').exists() else {}
            completed=(path/'done.json').exists() and summary.get('valid') and summary.get('completed')==4096
            exact=bool(completed and (arm=='identity' or (summary.get('reference_match_rate')==1 and probes(path)==probes(folder/f'{domain}-identity') and probes(path) is not None)))
            migration=bool(audit.get('commits',0)>0 and audit.get('issued_pairs')==audit.get('committed_pairs') and not audit.get('staging_skips'))
            paired=exact and (arm!='aero' or migration)
            requests=sorted(r['ttft_ms'] for r in map(json.loads,(path/'requests.jsonl').open()) if 'error' not in r) if completed else []
            rows.append(dict(domain=domain,arm=arm,completed=summary.get('completed'),exact=exact,actual_migration=migration,
                             observed_requests_per_s=summary.get('requests_per_s'),observed_mean_ttft_ms=summary.get('mean_ttft_ms'),
                             observed_p90_ttft_ms=requests[math.ceil(.9*len(requests))-1] if requests else '',
                             validated_requests_per_s=summary.get('requests_per_s') if paired else '',
                             commits=audit.get('commits'),committed_pairs=audit.get('committed_pairs'),eplb_updates=audit.get('eplb_updates')))
    write_csv(folder/'formal-summary.csv',rows)


def formal(args, folder, private, end):
    streams=prepare_formal(args.root,private,args.model)
    for domain in ('prover','book'):
        for arm in ('identity','aero','eplb'):
            if end-time.time()<8100:return
            try:
                formal_arm(args,folder,domain,arm,streams/f'{domain}-4096-1024-1.jsonl',end)
            except Exception as exc:
                run.event(folder,'failed',trial=f'{domain}-{arm}',error=type(exc).__name__)
                print(domain,arm,type(exc).__name__,str(exc),flush=True)
                if arm=='identity':break
            finally:
                formal_report(folder)


def alarm_timeout(*_):
    raise TimeoutError("Fixed-cohort arm time limit")


def execute(args):
    private=(args.root/'private').resolve(); end=run.deadline(args.until)
    folder=private/f'{args.model}-fixed-cohort-01'
    folder.mkdir(exist_ok=True)
    config=align(private,args.model,folder)
    runtime=patch_runtime(args.root,private,args.model)
    stream=private/f'{args.model}-dual-input-01/prover_book-2048-1024-1.jsonl'
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in ARMS:
            if end-time.time()<8100:
                break
            try:
                signal.signal(signal.SIGALRM,alarm_timeout)
                signal.alarm(600)
                one_arm(args,folder,runtime,arm,config,stream,end)
            except Exception as exc:
                run.event(folder,'failed',trial=arm,error=type(exc).__name__)
                print(arm,type(exc).__name__,str(exc),flush=True)
                if arm=='identity':
                    break
            finally:
                signal.alarm(0)
        rows=report(folder,folder/'report')
        passed=diagnostic_gate(folder,rows,config)
        run.write(folder/'gate.json',dict(passed=passed))
        if passed:
            formal(args,folder,private,end)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('align','run','report','prepare-formal'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--until');parser.add_argument('--port',type=int,default=31400);parser.add_argument('--out',type=Path);parser.add_argument('--arm',choices=ARMS)
    args=parser.parse_args();os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.action=='align':align((args.root/'private').resolve(),args.model,args.out)
    elif args.action=='report':report(args.root/'private'/f'{args.model}-fixed-cohort-01',args.out,args.arm)
    elif args.action=='prepare-formal':prepare_formal(args.root,(args.root/'private').resolve(),args.model)
    else:execute(args)
