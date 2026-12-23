"""Disk-bounded LOCAL-084 actual Qwen prefixes with frozen independent requests."""
import argparse
import asyncio
import csv
import hashlib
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
import qwen_local081_replay as previous

COHORTS = ('prover4096', 'book4096', 'prover1024', 'book1024')
MIN_FREE = 1024**3


def stream_path(private, cohort):
    source = private/('q235-prover-book-long-4096' if cohort.endswith('4096') else 'q235-prover-book-01')
    stream = next((source/'inputs').glob('*.jsonl'))
    if run.sha(stream) != stream.with_suffix('.sha256').read_text().strip():
        raise ValueError('Archived frozen stream changed')
    return source, stream


def decode_cohort(cohort):
    return ('prover' if cohort.startswith('prover') else 'book', 4096 if cohort.endswith('4096') else 1024)


def prepare(private, out):
    target = private/'q235-local084-runtime'
    if not target.exists():
        shutil.copytree(private/'q235-local081-runtime', target, symlinks=True, copy_function=os.link,
                        ignore=shutil.ignore_patterns('__pycache__'))
    models = target/'python/sglang/srt/models'
    for source, name in [('qwen_local084_hooks.py', 'b300_near_layer_hooks.py'),
                         ('qwen_local081_hooks.py', 'b300_local081_helpers.py')]:
        previous.atomic_copy(Path('B300')/source, models/name)
        compile((models/name).read_text(), name, 'exec')
    srcs = ('models/b300_local081_helpers.py','models/b300_near_layer_hooks.py','models/b300_near_layer_prior_hooks.py',
            'models/qwen3_moe.py','layers/moe/token_dispatcher/deepep.py','layers/moe/ep_moe/layer.py',
            'managers/pb_oeplb/paper_planner.py')
    source_hashes = {name:run.sha(target/'python/sglang/srt'/name) for name in srcs}
    frozen = private/'q235-local084-frozen'
    frozen.mkdir(exist_ok=False)
    # Exclude every original LOCAL-081 cohort, including the original failed 4096 attempt.
    catalogs = {}
    excluded = set()
    for cohort in COHORTS:
        source, stream = stream_path(private, cohort)
        domain, tokens = decode_cohort(cohort)
        rows = [(r['index'],r['input_sha256']) for r in map(json.loads, stream.open()) if r['domain']==domain]
        catalogs[cohort] = (stream, rows)
        capture = previous.capture_path(private, 'prover4096-full' if cohort=='prover4096' else cohort)
        check = run.read(capture/'client-check.json')
        start = check['request_start']
        excluded.update(sha for index,sha in rows if start <= index < start+12)
    used = set(excluded)
    manifests = []
    for shard in range(1, 11):
        for cohort in COHORTS:
            stream, rows = catalogs[cohort]
            chosen = []
            for index, sha in rows:
                if sha in used:
                    continue
                chosen.append(dict(index=index, input_sha256=sha))
                used.add(sha)
                if len(chosen)==12:
                    break
            manifests.append(dict(shard=f'{cohort}-{shard:02d}', cohort=cohort,
                                  stream=stream.name, requests=chosen))
    if any(len(m['requests'])!=12 for m in manifests):
        print('Actual independent request shortage recorded', flush=True)
    run.write(frozen/'manifest.json', dict(shards=manifests, source_sha256=source_hashes,
              original_excluded_unique=len(excluded), actual_new_unique=len(used-excluded)))
    out.mkdir(parents=True, exist_ok=False)
    previous.write(out/'coverage.csv', [dict(shard=m['shard'],cohort=m['cohort'],requested=12,
                  unique_selected=len(m['requests']),shortfall=12-len(m['requests'])) for m in manifests])
    (out/'provenance.md').write_text('Frozen in stream order before timing, no latency or planner benefit selection. All exact input digests from the previous four cohort captures and all new cross-cohort duplicate digests excluded. Request identifiers and inputs stay private. Actual new unique count '+str(len(used-excluded))+'; previous unique exclusion count '+str(len(excluded))+'. Existing corpus and native Identity streams reused.\n')
    print('Frozen', len(manifests), 'shards', len(used-excluded), 'unique new requests')


def config(private, shard, study=84):
    frozen = run.read(private/f'q235-local{study:03d}-frozen/manifest.json')
    return frozen, next(x for x in frozen['shards'] if x['shard']==shard)


def folder(private, shard, study=84):
    return private/f'q235-local{study:03d}-{shard}'


def execute(private, shard, until, study=84, layers=previous.LAYERS):
    target = private/f'q235-local{study:03d}-runtime'
    frozen, spec = config(private, shard, study)
    cohort = spec['cohort']
    domain, tokens = decode_cohort(cohort)
    if len(spec['requests'])!=12:
        raise ValueError('Incomplete frozen shard, recorded as shortage')
    if until-time.time()<8100 or shutil.disk_usage(private).free<MIN_FREE+128*1024**2:
        raise RuntimeError('Startup or disk budget')
    if any(run.sha(target/'python/sglang/srt'/name)!=sha for name,sha in frozen['source_sha256'].items()):
        raise ValueError('Frozen isolated runtime changed')
    root = folder(private, shard, study)
    root.mkdir(exist_ok=False)
    start = time.time()
    original = private/'q235-near-layer-matched-01'
    launch = run.read(original/'launch.json')
    command, flags = launch['argv'], launch['overrides']
    if tokens==4096:
        command.extend(('--chunked-prefill-size', str(tokens*int(command[command.index('--dp-size')+1]))))
    source, stream = stream_path(private, cohort)
    jobs, workload = client.prepare(stream)
    selected = [jobs[r['index']] for r in spec['requests']]
    for (meta,_), row in zip(selected,spec['requests']):
        if meta['input_sha256']!=row['input_sha256'] or meta['domain']!=domain or meta['input_tokens']!=tokens:
            raise ValueError('Frozen independent request differs from actual source')
    flags.update(PYTHONPATH=str(target/'python'), PYTHONDONTWRITEBYTECODE='1', B300_NEAR_LAYER_DIR=str(root),
                 B300_NEAR_LAYERS=','.join(map(str,layers)), B300_NEAR_SAMPLE_LIMIT='12', B300_LOCAL081_MODE='capture',
                 B300_LOCAL081_CAPTURE=str(root), B300_LOCAL081_TOKENS=str(tokens))
    manifest = dict(shard=shard, cohort=cohort, domain=domain, input_tokens=tokens, requests=12,
                    source_sha256=frozen['source_sha256'], code_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    model_revision=run.read(original/'manifest.json')['config']['index']['revision'], repeats=10)
    if study!=84:
        manifest.update(study=study, layers=list(layers), matched_prior_shard=shard)
    run.write(root/'manifest.json',manifest)
    run.write(root/'launch.json',dict(argv=command,flags=flags))
    port = command[command.index('--port')+1]
    model = Path(command[command.index('--model-path')+1])
    url = f'http://127.0.0.1:{port}'
    log = root/'server.log'
    run.event(root,'starting', shard=shard)
    try:
        with log.open('wb') as fp:
            proc = subprocess.Popen(command,env={**os.environ,**flags},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            run.write(root/'pid.json',dict(pid=proc.pid,started_ns=time.time_ns()))
            try:
                run.ready(proc,url,model,log,min(until-2700,time.time()+480))
                (root/'armed').touch()
                run.event(root,'replaying',shard=shard)
                rows,_ = asyncio.run(client.measure(url+'/generate',selected,1,1,1200,idle_timeout=900))
                with (root/'requests.jsonl').open('w') as fp:
                    for row in rows:
                        print(json.dumps(row),file=fp)
                refs = {r['index']:r for r in previous.records(source/'runs/prefill-prover_book-01-identity/requests.jsonl')}
                matching = sum(r.get('output_sha256')==refs[r['index']]['output_sha256'] and
                               r['input_sha256']==refs[r['index']]['input_sha256'] for r in rows if 'error' not in r)
                chunk = re.search(r'chunked_prefill_size=(\d+)', log.read_text(errors='replace'))
                actual_chunk = int(chunk[1]) if chunk else None
                audit = engine.audit(log,'identity')
                complete = sum('error' not in r and r.get('output_tokens')==1 for r in rows)
                run.write(root/'client-check.json',dict(requests=len(rows),completed=complete,matching_reference=matching,
                          actual_chunked_prefill_size=actual_chunk,identity_active=audit['active']))
                if complete!=12 or not audit['active'] or (tokens==4096 and actual_chunk!=4096):
                    raise ValueError('Actual full trigger flow incomplete or incorrect chunk')
            finally:
                run.stop(proc)
        run.event(root,'done',shard=shard,elapsed_s=time.time()-start)
    except BaseException as exc:
        run.event(root,'failed',shard=shard,error=type(exc).__name__,elapsed_s=time.time()-start)
        raise


def report(private, shard, out, study=84, layers=previous.LAYERS):
    root = folder(private, shard, study)
    _, spec = config(private,shard,study)
    domain,tokens = decode_cohort(spec['cohort'])
    plans = previous.records(root/'plans.jsonl')
    captures = previous.records(root/'capture-digests.jsonl')
    plan_digest = hashlib.sha256((root/'plans.jsonl').read_bytes()).hexdigest() if plans else None
    expected = {(layer,sample) for layer in layers for sample in range(12)}
    capture_keys = {(r['layer'],r['sample']) for r in captures if len(r['rank_sha256'])==8 and
                    sum(r['global_tokens'])==tokens and max(r['global_tokens'])==tokens}
    # Reuse the previous exact per-pair validation and K-common-support exporter.
    previous.LAYERS = layers
    previous.paths = lambda *_:(private,root)
    previous.mode_config = lambda *_:(spec['cohort'],'prefix',domain,tokens)
    previous.plan_data = lambda *_:(root/'plans.jsonl',plan_digest,plans)
    previous.report(private,shard,out)
    summary = run.read(out/'summary.json')
    summary['capture_complete'] = len(captures)==48 and capture_keys==expected and {(p['layer'],p['sample']) for p in plans}==expected
    summary['actual_complete'] = summary['actual_complete'] and summary['capture_complete']
    summary['shard'] = shard
    summary['status'].pop('trial',None)
    run.write(out/'summary.json',summary)
    table = out/'prefix-measurements.csv'
    if table.exists():
        rows = list(csv.DictReader(table.open()))
        lookup = {(str(p['layer']),str(p['sample'])):p for p in plans}
        for row in rows:
            plan = lookup[row['layer'],row['sample']]
            k = int(row['step'])
            row.update(total_swaps=plan['total_swaps'],stop_reason=plan['stop_reason'],plan_steps=plan['plan_steps'],
                       plan_checks=plan['plan_checks'],padded_peak_rows=plan['prefixes'][k]['padded_peak_rows'])
            for m in ('wall','cuda'):
                val = row[f'direct_{m}_saving_us']
                row[f'amortized_{m}_saving_us'] = float(val)/k if val and k else None
        previous.write(table,rows)
        previous.write(out/'prefix-full-by-input.csv',[r for r in rows if r['full']=='True'])
    (out/'provenance.md').write_text('LOCAL-084 actual Identity forward at each frozen serial request and layer. Captured hidden, IDs, gates and reference are held in GPU memory, hashed per rank and used unchanged through all direct and adjacent pairs; restored Identity weights before returning original output. No activation files accumulate. Exact full per-rank token context and all eight planner digests checked. Genuine zero-tolerance ordered planner with budget 300, ten alternating AB/BA repeats per pair, same first pair for K=1. K=0 is a separate baseline; amortized direct saving is median difference divided by K once. Adjacent saving is its own paired median. Raw request hashes, tensor hashes by rank, logs and reconstruction plan stay private.\n')
    print(json.dumps({k:summary[k] for k in ('shard','actual_complete','verified_pairs','restored_layer_inputs','actual_pair_repetitions','capture_complete','client_check','status')}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run','report'))
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--shard')
    p.add_argument('--until',default='2026-12-24T03:08:21Z')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    os.umask(0o077)
    def interrupted(*_):
        raise TimeoutError('Interrupted diagnostic')
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='prepare':
        prepare(a.private,a.out)
    elif a.action=='run':
        execute(a.private,a.shard,run.deadline(a.until))
    else:
        report(a.private,a.shard,a.out)


if __name__=='__main__':
    main()
