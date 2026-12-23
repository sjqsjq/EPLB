"""Matched-request confirmation on four independently selected Qwen layers."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import statistics

import qwen_local084 as base
import qwen_local081_replay as previous
import run

LAYERS = (11, 35, 58, 82)
STUDY = 85


def actual_requests(root):
    return [(r['index'], r['input_sha256']) for r in previous.records(root/'requests.jsonl')]


def prepare(private, out):
    original = run.read(private/'q235-local084-frozen/manifest.json')
    shards = [s for s in original['shards'] if int(s['shard'][-2:]) <= 4]
    if len(shards) != 16 or len({r['input_sha256'] for s in shards for r in s['requests']}) != 192:
        raise ValueError('Expected 16 original shards with 192 distinct requests')
    coverage = []
    for spec in shards:
        shard = spec['shard']
        old = base.folder(private, shard)
        expected = [(r['index'],r['input_sha256']) for r in spec['requests']]
        if actual_requests(old) != expected or run.read(old/'status.json')['action'] != 'done':
            raise ValueError('Original measured requests differ from frozen shard')
        checks = previous.records(old/'checked.jsonl')
        if {(r['layer'],r['sample']) for r in checks if r['restored']} != {(layer,s) for layer in previous.LAYERS for s in range(12)}:
            raise ValueError('Original layer coverage is incomplete')
        coverage.append(dict(shard=shard, actual_original_requests=12, planned_new_layer_inputs=48,
                             original_layers='24 28 44 71', new_layers='11 35 58 82', exact_frozen_request_order=True))
    source = private/'q235-local084-runtime'
    target = private/'q235-local085-runtime'
    for name, sha in original['source_sha256'].items():
        if run.sha(source/'python/sglang/srt'/name) != sha:
            raise ValueError('Original frozen runtime changed')
    # Hard-link unchanged files, replacing only the isolated hook atomically.
    shutil.copytree(source, target, symlinks=True, copy_function=os.link,
                    ignore=shutil.ignore_patterns('__pycache__'))
    hook = target/'python/sglang/srt/models/b300_near_layer_hooks.py'
    previous.atomic_copy(Path('B300/qwen_local084_hooks.py'), hook)
    compile(hook.read_text(), str(hook), 'exec')
    hashes = {name:run.sha(target/'python/sglang/srt'/name) for name in original['source_sha256']}
    frozen = private/'q235-local085-frozen'
    frozen.mkdir()
    run.write(frozen/'manifest.json', dict(shards=shards, layers=LAYERS, source_sha256=hashes))
    out.mkdir(parents=True, exist_ok=False)
    previous.write(out/'coverage.csv', coverage)
    (out/'provenance.md').write_text('First four previously frozen shards per cohort, in original interleaved order. All 192 actual original requests verified in exact frozen order before the new timing. Four preselected zero-based physical layers 11,35,58,82. Same requests across layers remain dependent. Only the layer-selection hook changed in the isolated hard-linked runtime; no active overlay altered. Private request hashes retained. GPU confirmation pending.\n')
    print('Prepared 16 shards, 192 matched original requests and 768 planned new layer inputs')


def report(private, shard, out):
    base.report(private, shard, out, study=STUDY, layers=LAYERS)
    root = base.folder(private, shard, STUDY)
    old = base.folder(private, shard)
    result = run.read(out/'summary.json')
    _, spec = base.config(private,shard,STUDY)
    expected = [(r['index'],r['input_sha256']) for r in spec['requests']]
    matched = actual_requests(root) == actual_requests(old) == expected
    result['exact_original_request_order'] = matched
    result['actual_complete'] = result['actual_complete'] and matched and result['client_check'].get('matching_reference') == 12
    table = out/'prefix-measurements.csv'
    if table.exists():
        rows = list(csv.DictReader(table.open()))
        by_input = {}
        for row in rows:
            key = (row['layer'],row['sample'])
            by_input.setdefault(key, {})[int(row['step'])] = row
        for row in rows:
            steps = by_input[row['layer'],row['sample']]
            k = int(row['step'])
            peak = int(row['padded_peak_rows'])
            row['cumulative_peak_blocks_reduced'] = (int(steps[0]['padded_peak_rows'])-peak)//128
            row['adjacent_peak_blocks_reduced'] = (int(steps[max(0,k-1)]['padded_peak_rows'])-peak)//128
        previous.write(table,rows)
        previous.write(out/'prefix-full-by-input.csv',[r for r in rows if r['full']=='True'])
        common = []
        for depth in range(1,7):
            support = [steps for steps in by_input.values() if all(k in steps and steps[k]['actual_valid']=='True' for k in range(depth+1))]
            for k in range(depth+1):
                selected = [steps[k] for steps in support]
                for layer in ('all', *map(str,LAYERS)):
                    cells = [r for r in selected if layer=='all' or r['layer']==layer]
                    if not cells:
                        continue
                    common.append(dict(depth=depth,step=k,layer=layer,layer_inputs=len(cells),
                                       requests=len({r['sample'] for r in cells}),
                                       mean_cumulative_peak_blocks_reduced=statistics.mean(r['cumulative_peak_blocks_reduced'] for r in cells),
                                       mean_adjacent_peak_blocks_reduced=statistics.mean(r['adjacent_peak_blocks_reduced'] for r in cells),
                                       mean_direct_wall_saving_us=statistics.mean(float(r['direct_wall_saving_us']) for r in cells),
                                       mean_incremental_wall_saving_us=statistics.mean(float(r['incremental_wall_saving_us']) for r in cells),
                                       mean_direct_cuda_saving_us=statistics.mean(float(r['direct_cuda_saving_us']) for r in cells),
                                       mean_incremental_cuda_saving_us=statistics.mean(float(r['incremental_cuda_saving_us']) for r in cells)))
        previous.write(out/'prefix-first-six-common-support.csv',common)
    run.write(out/'summary.json',result)
    with (out/'provenance.md').open('a') as fp:
        fp.write('LOCAL-085 uses the corresponding original LOCAL-084 request shard, with exact actual input order privately verified. New physical layers 11,35,58,82 only. Peak reductions are verified padded rows divided by 128; stepwise and cumulative values retained. Common support requires all steps through the specified depth. Original and new layer inputs share requests.\n')
    print(json.dumps({k:result[k] for k in ('shard','actual_complete','verified_pairs','restored_layer_inputs','actual_pair_repetitions','capture_complete','exact_original_request_order','client_check','status')}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run','report'))
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--shard')
    p.add_argument('--out',type=Path)
    p.add_argument('--until',default='2026-12-24T03:08:21Z')
    a = p.parse_args()
    os.umask(0o077)
    def stop(*_):
        raise TimeoutError('Interrupted diagnostic')
    signal.signal(signal.SIGTERM,stop)
    if a.action=='prepare':
        prepare(a.private,a.out)
    elif a.action=='run':
        base.execute(a.private,a.shard,run.deadline(a.until),study=STUDY,layers=LAYERS)
    else:
        report(a.private,a.shard,a.out)


if __name__=='__main__':
    main()
